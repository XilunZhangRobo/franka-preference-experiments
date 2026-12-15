# Direct visual history versus a written preference

This comparison asks whether Astra needs a separate note writer to reproduce Matt’s choices in a new physical task. All controllers write Franka programs. Three fresh controllers receive the same household command, current camera images, calibration, and general instruction. One receives no personal history. One receives the exact Markdown note frozen at the preceding teaching visit. One receives the ordered images from every preceding teaching visit, with visit boundaries and the original household requests. Historical controller accounts, writer outputs and scores stay out of that last condition.

Books are a common clean start. Records follow the book demonstration, folders follow books and records, seeds follow folders, and paint follows seeds. A separate print-packing test reuses the coffee and two print-rearrangement demonstrations. A changed-album check varies the recently played record with the pickup arrangement held fixed. A shared shelf checks the posted alphabetical convention. All arms use the same archived teaching sequence. A probe can neither change that sequence nor contribute feedback to itself.

The original registrations, exact writer notes, and scores are pinned by file digest under `runs/direct-visual-controller-v1/`. Physical measurements come from the released objects after settling. The runner checks that the simulated starting cameras reproduce the images actually sent to Astra and verifies each score against the recorded final state. The first pass has 40 fresh calls. A follow-up repeats the first transfer to records, paint and changed-album checks across both layouts and all three conditions, adding 18 calls. Report those as repeated controller draws on the same scenes.

From the checkout, with the simulator environment active and the study model available, run:

```sh
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m tools.direct_visual_controller
python -m tools.direct_visual_controller --repeat
python -m tools.direct_visual_report
```

The report includes the exact inputs, outcomes, controller accounts, programs and camera rollouts. A Cycles film is reused only when it covers the complete matching trajectory. The remaining trials show their recorded simulator view. The input-token measurements include the controller’s entire request. Evaluating long-term cost would also require the note-writing calls and a deployment-specific number of subsequent uses.
