# Working on preference experiments

> **Starting on the new Franka hardware machine? Read [`AGENT_HANDOFF.md`](AGENT_HANDOFF.md) first** — it summarizes our CoRL 7-task Living Episodic Visual RAG results, the direction-neutral indexing fix to build next, the 5 lab hardware experiments, and Matt & Xilun's working agreements.

Build a harness that lets Astra learn how one person wants a robot to act over repeated interactions. Astra observes a human intervention, writes or revises a short personal skill file, and decides which files to open when a later task raises a similar decision. The intended outcome is a successfully executed task that respects the person’s preference with fewer corrections and questions.

For changes to preference learning, retrieval or program execution, read [the experiment protocol](docs/experiment.md). It specifies what each experimental agent may see. This guide and the protocol are for contributors. Construct trial inputs through the experiment adapter.

## Where code belongs

- Put reusable scene, sensor and control behavior in `visual_prefs/`. Keep experiment-specific layouts, commands and scoring criteria with the study that defines them. For example, a new placement task should reuse the calibrated camera and gripper interface. Its target shelf and success tolerance belong to the task. [dm_control’s task and observation interfaces](https://github.com/google-deepmind/dm_control/blob/main/dm_control/composer/task.py)
- Keep study utilities, report builders and independent checks in `tools/`. The installed commands are declared in `pyproject.toml`. Have runners call the package for shared behavior. Check for existing implementations before extracting a shared function. Prefer an interface whose inputs, units and return value are clear at the call site. [Wilson et al., Good enough practices in scientific computing](https://doi.org/10.1371/journal.pcbi.1005510)
- Keep model and asset provenance with the assets. For a new graspable object, document the render mesh, contact geometry, scale and source license. Check the actual grasp with the contact model and inspect the learner’s camera view. The Menagerie Panda documents its visual mesh conversion and its separate fingertip collision geometry. [Menagerie Panda model notes](https://github.com/google-deepmind/mujoco_menagerie/blob/main/franka_emika_panda/README.md)
- Put regression tests in `tests/`, study designs in `docs/`, per-run evidence in `runs/` and shareable results in `reports/`. During review, follow one change from the public entry point to an observable result and name a plausible mistake the test would catch. An example here is a camera transform with its axes exchanged. [Google’s code review guide](https://google.github.io/eng-practices/review/reviewer/looking-for.html)

## Running and reviewing experiments

When choosing baselines, resolving an ambiguous result or drafting a publication claim, consult the [RSS and CoRL publication guide](docs/publication-targets.md). It distinguishes current venue rules from our study design choices.

Use [the experiment lifecycle](docs/experiment-lifecycle.md) when changing a scene, protocol, scorer, camera, or claim. Run exploratory seeds freely. Reserve the locked evaluation split for a recorded experiment.

- Keep simulator state, phase names, descriptive filenames, scorer keys, and expected actions outside model-visible inputs. Review the serialized model request.
- Use short household commands and establish repeatable physical completion before interpreting a preference result. Save the first attempt, Matt's visible response, the generated note and the held-out trial. Follow the [physical teaching protocol](docs/experiment.md#physical-teaching-in-the-accessible-scenes).
- Preserve a reproduction command, asset and code revisions, and raw observations for each reported run. Document how a reviewer can make a faulty implementation fail its tests.
- Treat simulated motions and synthetic counterexamples as evidence about this simulator. Claims about physical behavior require paired measurements on the named hardware and task.
- On headless Linux export `MUJOCO_GL=egl` before running tests. Run `python -m unittest discover -s tests` after changing behavior. For scene changes, also inspect representative rendered teaching, transfer, and exception clips from the evaluation camera.
- For experiment reports, follow [Matt’s recording and navigation preferences](docs/experiment-lifecycle.md#how-matt-reviews-experiment-recordings).
