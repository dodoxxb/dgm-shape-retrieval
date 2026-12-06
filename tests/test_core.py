import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits
from trimesh.creation import icosphere

from dgm.core.laplacian import cotangent_laplacian
from dgm.decision import Cell, replay
from dgm.descriptors import extract_features
from dgm.encoding import readout_matrix
from dgm.gallery import GALLERY_RULES, LeaveOneOutGallery, brute_ranks, rank_metrics, unit
from dgm.study import Shape, aggregate, audit, encode_study, extract_collection
from dgm.utils.io import load_mesh, save_off
from tools.prepare_meshes import convert


class GeometryTests(unittest.TestCase):
    def test_right_and_obtuse_triangles(self):
        for apex in (0., -.3):
            v = np.array([[0., 0., 0.], [1., 0., 0.], [apex, 1., 0.]])
            lap, mass = cotangent_laplacian(v, np.array([[0, 1, 2]]))
            a = lap.toarray()
            np.testing.assert_allclose(a, a.T)
            np.testing.assert_allclose(a.sum(1), 0, atol=1e-15)
            self.assertGreaterEqual(np.linalg.eigvalsh(a).min(), -1e-14)
            self.assertAlmostEqual(mass.diagonal().sum(), .5)
            self.assertAlmostEqual(a[1, 2], -apex/2)

    def test_sparse_scalar_and_batch(self):
        m = icosphere(subdivisions=1)
        methods = ("HKS16", "WKS16", "Moments96", "Moments2", "Self96", "Self4")
        with threadpool_limits(1):
            a = extract_features(m.vertices, m.faces, methods)
            b = extract_features(m.vertices, m.faces, methods, batched=True)
        for k, dim in zip(methods, (24,24,24,24,7,4)):
            self.assertEqual(a[k].shape, (len(m.vertices), dim))
            np.testing.assert_allclose(a[k], b[k], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(a["Self96"][:, :4], a["Self4"])

    def test_scale_metric(self):
        d = np.diff(np.eye(24), axis=0)
        c = readout_matrix(24, "contrast")
        s = readout_matrix(24, "smooth")
        np.testing.assert_allclose(c @ c.T, np.eye(24) + d.T@d, atol=1e-12)
        np.testing.assert_allclose(c @ s, np.eye(24), atol=1e-12)


class GalleryTests(unittest.TestCase):
    def test_exact_ranks_with_ties_antipodes_and_small_galleries(self):
        pts = np.array([[1,0], [1,0], [-1,0], [0,1], [0,-1], [0,-1.]])
        rng = np.random.default_rng(123)
        for z in (pts[:2], pts[2:5], pts, unit(rng.normal(size=(43,32)))):
            cache = LeaveOneOutGallery.prepare(z,block_rows=4)
            for rule in GALLERY_RULES:
                ix = np.stack([cache.rank(i,rule) for i in range(len(z))])
                np.testing.assert_array_equal(ix, brute_ranks(z,rule))
                for i, row in enumerate(ix):
                    self.assertCountEqual(row, set(range(len(z))) - {i})
                    self.assertNotIn(i, cache.neighbor_ids(i))

    def test_missing_relevant_item_in_gallery(self):
        m = rank_metrics(np.array([1,2]), np.array(["single", "pair", "pair"]), 0)
        self.assertEqual(m, dict(AP=0., top1=0., Hit5=0., Recall5=0.))

    def test_coordinate_replay_does_not_claim_global_optimum(self):
        cells = [Cell("WKS48","direct",.6), Cell("WKS48","G1",.4),
                 Cell("Self96","direct",.5), Cell("Self96","G1",.9)]
        best, history = replay(cells)
        self.assertEqual(best.key, ("WKS48", "direct"))
        self.assertEqual(history[-1]["visited"], 3)


class ReproductionTests(unittest.TestCase):
    def test_tosca_conversion_preserves_vertex_and_face_order(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
            np.savetxt(root/"t.vert", v)
            np.savetxt(root/"t.tri", [[2,1,3]], fmt="%d")
            convert("tosca", root, root/"output", [Shape(0,"t","t","aux")])
            result = load_mesh(root/"output/t.off")
            np.testing.assert_array_equal(result.vertices, v)
            np.testing.assert_array_equal(result.faces, [[1,0,2]])

    def test_target_aux_does_not_change_source_codes(self):
        rng = np.random.default_rng(11)
        with TemporaryDirectory() as temp, threadpool_limits(1):
            root = Path(temp)
            splits = {d: [Shape(i,str(i),str(i%2),"aux" if i<4 else "test") for i in range(8)]
                      for d in ("faust_reg", "tosca")}
            caches = {d: root/d for d in splits}
            for d, rows in splits.items():
                caches[d].mkdir()
                for row in rows:
                    np.savez(caches[d]/(row.shape_id+".npz"), HKS48=rng.random((30,24)))
            def source_targets():
                return {(s,t): z for s,t,_,_,_,z in encode_study(splits,caches,["HKS48"],[13])}
            before = source_targets()
            for row in splits["tosca"][:4]:
                np.savez(caches["tosca"]/(row.shape_id+".npz"), HKS48=rng.random((30,24)) + 10)
            after = source_targets()
            for target in splits:
                np.testing.assert_array_equal(before["faust_reg",target], after["faust_reg",target])
            self.assertFalse(np.array_equal(before["tosca","faust_reg"], after["tosca","faust_reg"]))

    def test_off_to_scores(self):
        base = icosphere(subdivisions=1)
        rng = np.random.default_rng(911)
        methods = ["HKS16", "WKS16", "Self96"]
        with TemporaryDirectory() as temp, threadpool_limits(1):
            root = Path(temp)
            splits, caches = {}, {}
            for ds in ("faust_reg", "tosca"):
                rows = [Shape(i,str(i),str(i%2),"aux" if i<4 else "test") for i in range(8)]
                for row in rows:
                    v = base.vertices * np.array([1, .8+int(row.label)*.4, 1.2])
                    v = v + rng.normal(scale=.02,size=v.shape)
                    save_off(root/ds/(row.shape_id+".off"),v,base.faces)
                splits[ds], caches[ds] = rows, root/(ds+"-cache")
                extract_collection(rows, root/ds, caches[ds], methods)
            out = audit(splits,caches,methods,[13],GALLERY_RULES)
            self.assertEqual(len(out), 192)
            self.assertTrue(all(0 <= r["AP"] <= 1 for r in aggregate(out)))


if __name__ == "__main__":
    unittest.main()
