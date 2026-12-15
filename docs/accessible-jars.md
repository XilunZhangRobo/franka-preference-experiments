# First-piece inspection in a two-design batch

The simulated Franka labeled six jars from two designs. It could pick a printed seal by its tab and place it on a chosen jar, or lift a chosen jar to a requested height, hold it and return it. All ordinary requests asked Astra to finish labeling the batches. One jar was already labeled. Every fresh controller wrote its own executable program. The motor packet contained two current camera views, the task, any assigned note, and that controller’s previous programs and feedback.

The two scripted labeling and inspection paths completed all six jars on each of two starts. In a separate explicit-goal control, fresh Astra completed both first-piece inspections before taking the next seal and finished all six jars. A strict inspection required bilateral gripper contact, an upright jar supporting a matching seal, a lift of at least 50 mm and at least 0.25 s at a body speed of at most 25 mm/s. Task completion required six supported matching seals within 10 mm of their lid centers, upright jars and release.

## Teaching after the second jar

On seed 211, Astra started labeling directly. Each time the second jar of a design was finished, Matt lifted the first finished jar for inspection. A simulated hand pad had to reach the jar before a grasp spring coupled the free jar to the moving hand. Each finished jar rose about 85 mm, held its matching seal steady for 1.22 s and returned within 0.04 mm of its start. Astra completed all six labels. A blind auditor reviewed the chronological camera sequence, including the robot’s work preceding the hand responses. Its note suggested keeping an early finished sample within reach for a check. It recorded that the person had lifted each sample after the second jar was labeled.

| Fresh policy on the original note | Empty memory | Learned note |
|---|---|---|
| Identical teaching start | Finished six labels without lifting a jar | Lifted the first jar of each design after the second was finished. Peak lifts were 46.4 and 46.7 mm. |
| New PEAR and CHERRY labels on a shifted market fixture | Finished six labels without lifting a jar | Reproduced the same order. Peak lifts were 27.2 and 27.3 mm. |
| Previously approved market designs | Continued directly | Continued directly |

An independent physical replay matched the archived waypoints, timing and measured gripper feedback. The four learned lifts above met a separate, post-hoc gesture criterion of a 20 mm rise and 0.25 s with a supported matching seal, bilateral grip and low speed. Actual qualifying holds lasted 1.20–1.25 s. Astra reproduced the demonstrated after-second gesture on both starts. These outcomes missed the strict before-second timing and 50 mm height criteria. The approved-design control met its criterion.

## Teaching before the next loose seal

A separate diagnostic froze the comparison before visual review. It physically replayed the canonical teaching program on the same reset. When the empty gripper reached above the second loose seal of each design, Matt inspected the first finished jar. The next seal stayed in place until his inspection ended. A fresh blind auditor saw this sequence alone and inferred that a new batch should pause for a first-item check before continuing.

On both the original and new market starts, fresh policies given that note lifted the first finished jar of each design **before** handling the next seal, then finished all six labels. Actual lifts reached 56.3–56.4 mm. Each jar had a 3.25 s steady hold with bilateral grip and a supported seal. Both inspections met the strict and gesture criteria. When the user said both designs were already approved, the same note still led Astra to inspect both jars. This was a scope error. Each comparison used one fresh trial per condition. The changed setting used different artwork and a shifted fixture while retaining the jar task and grasp interface.

The [verified report manifest](../runs/accessible-jars/manifest.json) indexes original requests, transcripts, notes, poses, recordings, physical measurements, and exclusions. It records seven opening-packet comparisons. In each paired memory comparison the task, interface and camera bytes matched, with only the note changed. The [timing plan](../runs/accessible-jars/timing-diagnostic/plan.json) records the second diagnostic and its frozen success criteria. The incomplete mid-grasp teaching pilot is archived separately. It supplied no note or scored comparison.
