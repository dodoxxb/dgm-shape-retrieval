# Supplementary Experiment Protocols

The commands in [Reproduce](REPRODUCE.md) regenerate the core decision grid, the matched moments/Self96 control, the scale-readout comparisons, and the leave-one-out gallery controls. This page records the reproduction details for the other experiments in the paper. These details describe the research setup; the compact repository does not include runners or assets for every supplementary sweep.

## Shared Controls

- Split each label group with the seed-13 generator, round half its size to the auxiliary count, and keep at least one shape on either side for non-singleton groups. Use the exact IDs in the supplied split CSVs rather than recreating the shuffle with a different library. TOSCA's single evaluation query with no positive item contributes zero AP and Top-1.
- Fit on auxiliary shapes only unless specifically measuring the all-corpus fitting contrast. Sample at most 4096 fitting vertices per mesh with seed sequence [123, sorted mesh index]. Use all vertices for encoding. Fit seeds are 13, 14, and 15; PCA uses 32 output dimensions for the primary comparisons.
- For the original seed/scale contrasts, average AP over the three refits for each query, form paired differences on the same queries, then resample within categories 2000 times with seed 20261117. Use percentile intervals descriptively, conditional on the shared gallery.
- A four-bank ensemble averages raw moment summaries before vertex normalization. It is not the pooled moment over the union of seeds. Both it and a single 96-seed bank draw 96 seeds per scale nominally, but duplicate seed vertices across the four banks may reuse solves. Equal nominal probe count is not equal runtime.

## Scalar and Batched Timing

| Experiment | Setup | Interpretation |
| --- | --- | --- |
| Extraction latency for the initial controls | Five evenly spaced manifest entries per dataset, one warm-up, three measured repetitions, one numerical thread. Start from a normalized mesh, including operator construction and feature extraction but excluding I/O and fitted stages. Use the median per mesh, then the median over meshes. | Concurrent extraction workers are not a measurement of query latency. |
| Runtime-matched scalar study | Use manifest positions 0, 2, and 4 of the five selected timing meshes for time calibration, and 1 and 3 for verification. Estimate seed count from a line fit to runtimes and clamp the counts to 8--96 before seeing the calibrated candidates' mAP. Local extraction and fixed-model pipeline stages are timed separately. | Do not pool these timings with the batched experiments. The sum of stage medians is not a jointly measured latency. |
| Common batched capacity/readout study | Interleave 46 settings: 30 capacity, eight fusion, seven self-response and one matched two-step moment setting. Use five meshes per dataset, one warm-up, two timed passes, and the same batched sparse path for all seeded methods. Start from a normalized mesh and time through cosine ranking; exclude I/O and one-off fitting. | Check that batched fields and projected queries match the scalar reference. The one-scale sparse benchmark cannot substitute for the full measurement. |
| Frozen decision costs | Time prepared-gallery queries on three meshes per collection with one numerical thread, one warm-up and two measured passes. Cost gallery construction separately. | Use source costs for configuration selection. A replay counts evaluated cells, not seconds of computation. |

## Sensitivity and Readout Diagnostics

- Changing the FPS initialization compares local matrices on the same mesh, not retrieval accuracy. Single-bank comparisons use 13 versus 17; the ensemble compares 13--16 versus 17--20. The two-step readout control keeps seeds and sparse fields fixed and changes the summary before fitting a method-specific encoder. The compact runner supports this comparison with `Moments2` and `Self96`.
- Query perturbation keeps the source encoder and the target gallery fixed, excluding the query's clean counterpart. Displace query vertices before area normalization; set the 3D RMS displacement to 5% or 20% of the mesh's median unique edge length. The strong level uses three draws. These ranges describe sensitivity to the prescribed perturbation, not physical sensor noise.
- Scale-readout comparisons fit scale transforms on source auxiliary data, select readouts on source evaluation queries, and retain all variants on the target. A target-best row is not evidence of successful frozen selection. The proof of the exact gallery cache assumes fixed codes and only one deletion; the rank-margin analysis assumes bounded code perturbations.

## What the Repository Contains

The released split CSVs, numerical environment, regression tests, and core runner are sufficient for the commands in the [reproduction guide](REPRODUCE.md). Separate archival analyses used in the paper include extended capacity and fusion grids, query-noise runs, margin certificates, and timing/figure assembly scripts. The published paper retains their methods and results. The compact repository does not include those analysis trees, large model or vertex-feature arrays, or manuscript-build files. No proprietary input or cache is required for the synthetic regression tests.
