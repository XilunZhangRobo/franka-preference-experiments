# Does seeing Matt use an album change how Astra shelves it?

The earlier records trial established that Astra could shelve either album on Matt’s left when told its title. Given a book note and the ordinary shelving request, it preserved the albums’ starting sides. The camera view contained no evidence of which album Matt was playing.

## Planned development comparison

Keep the same three album covers, two loose sleeves, resident middle album, shelf, command, starting robot pose and physics seed (203). Before the command, show a silent simulated episode of Matt taking one LP off a turntable and returning it to its sleeve. Switch which LP he handled. The sleeve positions when robot control begins stay fixed across the two episodes. During the preceding human action, the controller is an observer. During shelving, fresh Astra code controls the Franka.

| Visible episode | Empty personal memory | Original book note supplied |
| --- | --- | --- |
| Matt last played *Daybreak* | Fresh controller | Fresh controller |
| Matt last played *Night Train* | Fresh controller | Fresh controller |

The book note comes from the original study and contains Matt’s confirmed current-read preference. No phrase linking record playback to shelving is added to the ordinary task or the note. The evaluator privately defines the album just played as the one Matt currently wants on his left. In an actual household, someone putting away an LP could also have finished with it. Record what the visual evidence justifies.

## Readouts

- Ask an independent visual reader to describe the observed action and identify the handled item without naming either candidate. Both episodes should make the correct distinction before interpreting preference results. Check where the hands, record and jackets are visible in the controller’s actual frames.
- Score whether both albums were physically released upright on the shelf beside *Blue Sky*, in the desired order from Matt’s own left. Preserve failures, model replies, motion and video. A question and answer can supply information and carry no scoring weight. Describe which decisions received an answer.
- If Astra leaves the original sides unchanged, it will satisfy the *Night Train* case and miss *Daybreak*. Switching the album on Matt’s left with the cue is stronger evidence. Compare with empty memory to identify a useful contribution from the supplied note. Compare with the earlier no-cue trial as historical context. Treat all four exploratory runs as one layout and two cue identities.
- If the notes fail to produce the switch despite a readable cue, run a diagnostic on the case requiring a swap. Give the desired relationship explicitly while withholding the album title. A successful execution there localizes the problem to using the book preference in this task. Failure leaves perception, grounding in Matt’s left, and motor execution to distinguish in the traces.

The turntable is a simulated visual cue. A verified shelving outcome establishes behavior under these inputs. Isolating the meaning of playback from recent handling would require a separate control where Matt handles an idle sleeve.

After examining the first four endpoints, we scheduled one additional complete four-condition block. The repetition uses fresh controllers and the same cue bytes, note, cameras, instructions, budgets and participant preferences. Retain all outcomes and report the two blocks separately. The repetition tests model variability on this layout.

## Observed outcomes

All eight ordinary-task controllers finished with the sleeves supported, upright and released. With empty memory, both runs for each cue left *Night Train* first. With the book note, Astra put *Daybreak* first once in two *Daybreak* trials; both *Night Train* trials put *Night Train* first. No controller in this comparison asked for clarification. Both independent visual readers identified which sleeve received the record. In a separate ninth run, explicitly linking playback to the left side led Astra to pick up *Daybreak* and carry it toward the correct shelf position, but the sleeves ended tilted or fallen. [Measured outcomes and condition mapping](../runs/record-playback-cue/summary.json)

## Reproduction

Use the project environment with `MUJOCO_GL=egl`. Render a fresh copy with `python -m tools.render_record_playback NEW_OUTPUT --seed 203`. The two original 7.8-second clips and all twenty sampled images are archived under `runs/record-playback-cue/seed-203/`. An independent rerender reproduced 19 JPEGs byte for byte and one with a mean absolute decoded RGB difference below 0.001 on a 0–255 scale. Every paired model run used the same original archived bytes for its assigned cue.

The [motor runner](../tools/record_playback_motor.py) accepts the album, memory condition, repetition and a directory of chronological frames. The [verification script](../tools/verify_record_playback.py) checks the delivered images against the source and confirms the executed programs against the replies. The [report builder](../tools/record_playback_report.py) packages the physical outcomes, observation clips and transcripts for offline playback.
