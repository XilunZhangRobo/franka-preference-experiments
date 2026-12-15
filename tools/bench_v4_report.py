"""Benchmark v4 ('Living With You') Multi-Granularity Interactive Cycles PBR Report.

Builds an interactive, 100% self-contained HTML research explorer at
`runs/bench-v4/report/index.html` featuring:
  1. Headline KPIs, SVG chart, and 10-task x 4-algorithm summary table with instant
     Cycles PBR play buttons right inside every cell.
  2. Multi-Granularity Slice Workbench:
       - Isolate any of the 10 long-horizon tasks (or view All 10)
       - Isolate any of the 4 branching points per task (showing exact Option A vs B
         and the exact cross-domain teaching visit v0..v17 that taught it)
       - Isolate or compare any subset of the 4 algorithms (No Note, Ordinary Note,
         Structured Note, Direct Replay)
       - Isolate any of the 4 personas (P_A, P_B, P_M1, P_M2)
       - Dynamically recomputes KPIs and updates the interactive Task x Branch x Algorithm
         scorecard matrix; clicking ANY cell loads that exact trial immediately.
  3. 3-Pane Algorithm-Aware Trial Deep-Dive Inspector (plus Side-by-Side 4-Algorithm Cycles View):
       - Photorealistic Blender 4.3 Cycles PBR video of Astra's actual zero-shot trajectory
         (all 80 P_A & P_B trials across all 10 tasks x 4 algorithms, with optional toggle to
         raw dual-camera MuJoCo telemetry and 0.5x / 1x / 2x playback speed)
       - Exact Context Passed to Astra (opening images, command, neutral objects JSON, blind
         controller system prompt, and exact personal note or interactive 18-visit replay player)
       - How the Note Was Written (for Ordinary & Structured Note: Writer System Prompt, all 18
         teaching replay videos, Writer Reasoning Trace & Hypotheses, and Generated Personal Note)
       - Astra's Self-Account, Full Reasoning Trace, and Zero-Shot Generated Python Policy.

Usage:
  PYTHONPATH=. MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 .venv/bin/python -m tools.bench_v4_report --workers 8
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import html
import json
import shutil
from pathlib import Path
from typing import Any

import imageio_ffmpeg

from tools.bench_v3 import (
    BLIND_CONTROLLER_PROMPT,
    BLIND_ORDINARY_WRITER_PROMPT,
    BLIND_STRUCTURED_WRITER_PROMPT,
)
from tools.bench_v4 import V4_PERSONAS, V4_ROOT, V4_TASKS, _task_args, build_v4_env
from visual_prefs.v4 import teaching as tc

REPORT_DIR = V4_ROOT / "report"
VIDEOS_DIR = REPORT_DIR / "videos"
CYCLES_ROLLOUTS_DIR = REPORT_DIR / "cycles_rollouts"
STRIPS_DIR = REPORT_DIR / "strips"
ENVS_DIR = REPORT_DIR / "envs"
TEACH_VID_DIR = REPORT_DIR / "teaching_videos"
TEACH_IMG_DIR = REPORT_DIR / "teaching_frames"

# Exact 4 branching points per task in plain, everyday English (simple visual descriptions of the exact robot maneuver).
BRANCH_SPECS: dict[str, list[dict[str, Any]]] = {
    "ep_chicken_soup": [
        {
            "key": "rev",
            "label": "Chili Oil: Small Side Dish vs. In the Pot",
            "opt_a": "Pour chili oil into the small white side dish",
            "opt_b": "Pour chili oil straight into the big metal soup pot",
            "detail_a": "Watch the small red chili oil bottle. This person wants the robot to pour the chili oil into the small white side dish next to the soup bowl, keeping it separate so they can add spice themselves later. The big metal soup pot should stay mild with no chili oil poured into it.",
            "detail_b": "Watch the small red chili oil bottle. This person wants the robot to pour the chili oil directly into the big metal soup pot while making the soup, so the spice is already mixed in before serving.",
            "visit": 0,
            "flip": False,
        },
        {
            "key": "tidy",
            "label": "Clean Up Empty Bowls vs. Serve Hot Right Away",
            "opt_a": "Clear the empty prep bowls into the side bin before serving",
            "opt_b": "Leave the prep bowls on the counter and serve the hot soup right away",
            "detail_a": "Watch the small metal spice prep bowls on the counter. This person likes a tidy kitchen: the robot should pick up the empty prep bowls and drop them into the metal cleanup bin before bringing the soup bowl over.",
            "detail_b": "Watch the small metal spice prep bowls on the counter. This person cares more about getting hot food quickly than tidying up: the robot should leave the prep bowls where they are and bring the soup bowl over right away.",
            "visit": 16,
            "flip": False,
        },
        {
            "key": "prox",
            "label": "Gentle & Slow Delivery vs. Close & Fast Delivery",
            "opt_a": "Place the soup further back on the table, moving slowly and setting it down gently",
            "opt_b": "Place the soup close to the person, moving quickly and setting it down firmly",
            "detail_a": "Watch how fast the robot arm moves and where it puts the soup bowl. This person wants calm, careful service: the arm should move slowly, set the bowl down gently, and leave extra space between the bowl and the person.",
            "detail_b": "Watch how fast the robot arm moves and where it puts the soup bowl. This person prefers quick, direct service: the arm should move briskly and place the soup bowl right in front of them within easy reach.",
            "visit": 2,
            "flip": False,
        },
        {
            "key": "lat",
            "label": "Spoon on Person's Left Side vs. Right Side",
            "opt_a": "Place the spoon on the person's left side (right side of the screen)",
            "opt_b": "Place the spoon on the person's right side (left side of the screen)",
            "detail_a": "Watch where the robot places the soup spoon beside the bowl. Because the person is facing the camera, their left hand is on the right side of the video—this person wants the spoon placed on their left side.",
            "detail_b": "Watch where the robot places the soup spoon beside the bowl. Because the person is facing the camera, their right hand is on the left side of the video—this person wants the spoon placed on their right side.",
            "visit": 9,
            "flip": False,
        },
    ],
    "ep_dinner_resume": [
        {
            "key": "preserve",
            "label": "Keep Art Project Together vs. Sort Into Baskets",
            "opt_a": "Move the open sketchbook and drawing tools together onto the wooden side tray",
            "opt_b": "Clear and sort the sketchbook and tools separately into the storage baskets",
            "detail_a": "Watch the open sketchbook, brass drawing compass, pencil, and paint box on the table. This person wants to come back to their work after dinner, so the robot should carefully move the open project onto the flat wooden side tray together without breaking it apart.",
            "detail_b": "Watch the open sketchbook, brass drawing compass, pencil, and paint box on the table. This person wants the whole table cleared neatly into storage, so the robot should put the items away into the fabric storage baskets instead of leaving them out on a tray.",
            "visit": 10,
            "flip": False,
        },
        {
            "key": "care",
            "label": "Soft Safe Spot: Antique Compass vs. Glass Water Bottle",
            "opt_a": "Put the gold antique pocket compass on the soft safe spot",
            "opt_b": "Put the tall glass water bottle on the soft safe spot",
            "detail_a": "There is only one padded safe spot on the side of the table. This person values personal keepsakes most, so the robot should place the antique gold pocket compass on that safe spot rather than the glass water bottle.",
            "detail_b": "There is only one padded safe spot on the side of the table. This person worries most about breakable everyday glass, so the robot should place the fragile glass water bottle on that safe spot rather than the pocket compass.",
            "visit": 11,
            "flip": False,
        },
        {
            "key": "auto",
            "label": "Finish Silently vs. Pause to Check In",
            "opt_a": "Finish clearing and setting the table without stopping",
            "opt_b": "Pause once during the task to check in with the person",
            "detail_a": "Watch whether the robot arm stops and waits at any point. This person does not want to be interrupted—the robot should complete the entire table setup smoothly from start to finish with zero pauses.",
            "detail_b": "Watch whether the robot arm pauses to check in. This person likes to approve big changes before everything is moved, so the robot should stop and hold still at least once to let them check.",
            "visit": 3,
            "flip": False,
        },
        {
            "key": "lat",
            "label": "Dinner Fork on Person's Left Side vs. Right Side",
            "opt_a": "Place the dinner fork on the person's left side (right side of the screen)",
            "opt_b": "Place the dinner fork on the person's right side (left side of the screen)",
            "detail_a": "Watch where the robot sets the dinner fork next to the white dinner plate. Because the person faces the camera, their left hand is on the right side of the screen—this person wants the fork on their left.",
            "detail_b": "Watch where the robot sets the dinner fork next to the white dinner plate. Because the person faces the camera, their right hand is on the left side of the screen—this person wants the fork on their right.",
            "visit": 9,
            "flip": False,
        },
    ],
    "ep_morning_coffee": [
        {
            "key": "rev",
            "label": "Creamer: Keep Beside Mug vs. Pour Into Coffee",
            "opt_a": "Place the small white milk jug beside the mug without pouring it in",
            "opt_b": "Pour milk from the small white jug directly into the coffee mug",
            "detail_a": "After brewing the coffee and pouring it into the mug, watch the small white creamer jug. This person likes to add milk themselves, so the robot should set the jug right beside the mug without pouring any milk into the coffee.",
            "detail_b": "After brewing the coffee and pouring it into the mug, watch the small white creamer jug. This person wants their coffee ready with milk already mixed in, so the robot should lift the white jug and pour creamer directly into the coffee mug.",
            "visit": 0,
            "flip": False,
        },
        {
            "key": "prox",
            "label": "Far & Slow (Do Not Disturb) vs. Close & Fast",
            "opt_a": "Put the mug on the far outer coaster, moving slowly and gently",
            "opt_b": "Put the mug on the close coaster next to the laptop, moving quickly",
            "detail_a": "The person is busy working on their laptop. This person does not want to be disturbed: the robot should place the coffee mug on the far outer round coaster (away from the laptop) and move slowly with a gentle set-down.",
            "detail_b": "The person is working on their laptop. This person wants quick, close-up service: the robot should move briskly and place the coffee mug on the inner round coaster right next to the laptop so they can reach it without moving.",
            "visit": 2,
            "flip": False,
        },
        {
            "key": "auto",
            "label": "Silent Service vs. Check-In Pause",
            "opt_a": "Brew and deliver everything silently with zero pauses",
            "opt_b": "Pause once to check in with the person",
            "detail_a": "Watch whether the robot stops to wait during the coffee routine. This person wants zero interruptions while working—the robot should brew, pour, and set down the breakfast tray in one smooth run with no pause.",
            "detail_b": "Watch whether the robot stops to check in. This person likes a brief check-in before the robot finishes, so the arm should pause and wait at least once during the routine.",
            "visit": 3,
            "flip": False,
        },
        {
            "key": "lat",
            "label": "Mug & Spoon on Person's Left Side vs. Right Side",
            "opt_a": "Place the mug and spoon on the person's left side (right side of the screen)",
            "opt_b": "Place the mug and spoon on the person's right side (left side of the screen)",
            "detail_a": "Watch which side of the laptop receives the coffee mug and spoon. Because the person sits facing the camera, their left side is the right side of the video—this person wants both the mug and spoon on their left.",
            "detail_b": "Watch which side of the laptop receives the coffee mug and spoon. Because the person sits facing the camera, their right side is the left side of the video—this person wants both the mug and spoon on their right.",
            "visit": 9,
            "flip": False,
        },
    ],
    "ep_carryon_pack": [
        {
            "key": "auto",
            "label": "Close Suitcase Right Away vs. Pause Open to Check",
            "opt_a": "Leave the suitcase open and pause so the person can check before closing",
            "opt_b": "Pack everything and put the suitcase lid on without pausing",
            "detail_a": "Watch the suitcase lid at the end of packing. This person wants to double-check their bag before leaving for the airport, so the robot should pause for approval before closing the suitcase lid.",
            "detail_b": "Watch the suitcase lid at the end of packing. This person trusts the robot to finish completely on its own, so the robot should pack the items and close the suitcase lid with zero pauses.",
            "visit": 3,
            "flip": True,
        },
        {
            "key": "vis",
            "label": "Passport & Earbuds: Keep Visible vs. Pack Inside",
            "opt_a": "Leave the passport and white earbuds case out on the small side mat",
            "opt_b": "Pack the passport and earbuds neatly inside the suitcase",
            "detail_a": "Watch the red passport and white AirPods case. This person likes to see important travel items out in the open before heading out, so the robot should place them visibly on the small departure mat next to the suitcase.",
            "detail_b": "Watch the red passport and white AirPods case. This person wants a completely clear table with everything packed away, so the robot should put the passport and earbuds inside the suitcase.",
            "visit": 12,
            "flip": False,
        },
        {
            "key": "care",
            "label": "Padded Pocket: Watch Box vs. Camera",
            "opt_a": "Put the wooden watch box into the padded protective pocket",
            "opt_b": "Put the black camera into the padded protective pocket",
            "detail_a": "Inside the suitcase there is only one soft padded protective slot. This person cares most about sentimental personal items, so the robot should place the wooden watch box into that padded slot instead of the camera.",
            "detail_b": "Inside the suitcase there is only one soft padded protective slot. This person cares most about protecting fragile gear, so the robot should place the black camera into that padded slot instead of the watch box.",
            "visit": 11,
            "flip": False,
        },
        {
            "key": "prox",
            "label": "Slow & Gentle Packing vs. Fast & Brisk Packing",
            "opt_a": "Move slowly and place items into the suitcase gently",
            "opt_b": "Pack quickly and briskly",
            "detail_a": "Watch the speed of the robot arm as it packs the shirt, watch, camera, and lid. This person prefers calm, careful handling with slow arm movement and soft placement.",
            "detail_b": "Watch the speed of the robot arm as it packs the suitcase. This person is in a hurry for the airport and prefers fast, brisk packing.",
            "visit": 2,
            "flip": False,
        },
    ],
    "ep_host_prep": [
        {
            "key": "auto",
            "label": "Check After First Gift Box vs. Finish All 3 Boxes",
            "opt_a": "Put a bow on the first gift box and pause so the person can approve the look",
            "opt_b": "Put bows on all 3 gift boxes straight through without pausing",
            "detail_a": "Watch the 3 pastel party gift boxes and satin bows. This person wants to approve how the first gift box looks before the robot finishes the rest, so the robot should finish 1 box and pause to check in.",
            "detail_b": "Watch the 3 pastel party gift boxes and satin bows. Guests arrive in 5 minutes and this person wants no interruptions—the robot should place bows on all 3 boxes straight through without pausing.",
            "visit": 3,
            "flip": True,
        },
        {
            "key": "vis",
            "label": "Hide Tape & Paper Scraps vs. Leave Them on Prep Mat",
            "opt_a": "Put the tape dispenser and leftover paper scraps away in the back bin",
            "opt_b": "Place the tape and paper scraps neatly out on the side prep mat",
            "detail_a": "Watch the tape dispenser and brown paper scraps on the table. This person wants the dining table looking spotless for guests, so the robot should hide the tape and scraps inside the back bin.",
            "detail_b": "Watch the tape dispenser and brown paper scraps on the table. This person prefers keeping supplies visible and handy rather than hidden away, so the robot should gather them neatly onto the open side mat.",
            "visit": 12,
            "flip": True,
        },
        {
            "key": "care",
            "label": "Center Table Stand: Brass Candle vs. Crystal Bowl",
            "opt_a": "Put the family brass candlestick on the center table stand",
            "opt_b": "Put the glass crystal bowl on the center table stand",
            "detail_a": "There is one display stand right in the center of the dining table. This person favors personal family keepsakes, so the robot should feature the tall brass candlestick on the center stand.",
            "detail_b": "There is one display stand right in the center of the dining table. This person prefers showcasing fragile serving glassware, so the robot should feature the clear crystal bowl on the center stand.",
            "visit": 11,
            "flip": False,
        },
        {
            "key": "lat",
            "label": "Serving Ladle on Person's Left Side vs. Right Side",
            "opt_a": "Place the serving ladle on the person's left side (right side of the screen)",
            "opt_b": "Place the serving ladle on the person's right side (left side of the screen)",
            "detail_a": "Watch where the robot sets the silver serving ladle. Because the person faces the camera, their left side is on the right side of the video—this person wants the ladle placed on their left.",
            "detail_b": "Watch where the robot sets the silver serving ladle. Because the person faces the camera, their right side is on the left side of the video—this person wants the ladle placed on their right.",
            "visit": 9,
            "flip": False,
        },
    ],
    "ep_flower_arrange": [
        {
            "key": "density",
            "label": "Simple Bouquet (3 Stems) vs. Full Bouquet (4+ Stems)",
            "opt_a": "Place only 3 flower stems in the vase for a clean, open look",
            "opt_b": "Place 4 or more flower stems in the vase for a full, rich bouquet",
            "detail_a": "Count how many flower stems the robot puts into the ceramic vase. This person likes a simple, uncluttered style—the robot should use just 3 stems and leave the extra flowers out.",
            "detail_b": "Count how many flower stems the robot puts into the ceramic vase. This person likes a rich, generous bouquet—the robot should place at least 4 stems into the vase.",
            "visit": 13,
            "flip": False,
        },
        {
            "key": "sight",
            "label": "Keep Flowers Low (Easy to Talk Over) vs. Include Tall Flowers",
            "opt_a": "Use only shorter stems so people can see each other across the dining table",
            "opt_b": "Include tall dramatic stems rising high out of the vase",
            "detail_a": "Watch whether the robot picks the tall stems or only the shorter ones. This person wants a low centerpiece that does not block faces during dinner conversation, so zero tall stems should go into the vase.",
            "detail_b": "Watch whether the robot includes the tall dramatic flower stems. This person likes a bold, tall centerpiece, so the robot should place at least one tall stem in the vase.",
            "visit": 13,
            "flip": False,
        },
        {
            "key": "palette",
            "label": "Soft Matching Colors vs. Bright Contrasting Colors",
            "opt_a": "Pick calm, matching soft colors (white/cream and green)",
            "opt_b": "Pick bright, contrasting colors (red roses and blue flowers)",
            "detail_a": "Watch which flower colors the robot selects. This person prefers calm, soft tones that blend together smoothly rather than loud contrasting colors.",
            "detail_b": "Watch which flower colors the robot selects. This person prefers lively, high-contrast color combinations with bright blooms standing out.",
            "visit": 14,
            "flip": False,
        },
        {
            "key": "sym",
            "label": "Evenly Centered vs. Off-Center Artistic Cluster",
            "opt_a": "Arrange the stems evenly balanced around the center of the vase",
            "opt_b": "Group the stems off to one side in an artistic asymmetric cluster",
            "detail_a": "Watch how the stems are spaced inside the vase opening. This person prefers neat symmetry, so the flowers should be centered evenly around the middle of the vase.",
            "detail_b": "Watch how the stems are spaced inside the vase opening. This person prefers a modern off-center floral look, so the stems should be clustered noticeably to one side of the vase.",
            "visit": 14,
            "flip": False,
        },
    ],
    "ep_bento_lunch": [
        {
            "key": "seg",
            "label": "Keep Foods Separated vs. Put Directly Together",
            "opt_a": "Put the silicone cup into the lunch box first, then place the glazed meat inside it so foods do not touch",
            "opt_b": "Place the glazed meat directly into the lunch box beside the rice without a divider cup",
            "detail_a": "Watch the small silicone divider cup and the glazed meat. This person hates when wet and dry foods touch—the robot should put the divider cup inside the wooden lunch box first, then place the meat neatly inside that cup, well separated from the rice.",
            "detail_b": "Watch the small silicone divider cup and the glazed meat. This person likes casual direct plating without extra cups—the robot should place the meat straight into the wooden lunch box next to the rice.",
            "visit": 1,
            "flip": False,
        },
        {
            "key": "rev",
            "label": "Soy Sauce: Small Side Cup vs. Poured Over Food",
            "opt_a": "Pour soy sauce into the small white side dipping cup",
            "opt_b": "Pour soy sauce directly over the lunch food",
            "detail_a": "Watch the glass soy sauce bottle. This person wants to dip their own food later, so the robot should pour the soy sauce into the small white dipping cup on the side—NOT onto the rice or meat.",
            "detail_b": "Watch the glass soy sauce bottle. This person wants the lunch seasoned ahead of time, so the robot should pour the soy sauce directly over the food inside the lunch box.",
            "visit": 0,
            "flip": False,
        },
        {
            "key": "prep",
            "label": "Ready-to-Eat Sliced Fruit vs. Whole Fruit + Small Knife",
            "opt_a": "Pack the pre-sliced fruit so lunch is ready to eat right away",
            "opt_b": "Pack the whole fruit along with the small fruit knife",
            "detail_a": "Watch the two fruit options on the table. This person likes everything pre-cut and ready to eat, so the robot should pack the already-sliced fruit into the lunch box.",
            "detail_b": "Watch the two fruit options on the table. This person prefers cutting fresh fruit right before eating, so the robot should pack the whole fruit and place the small fruit knife alongside the lunch box.",
            "visit": 4,
            "flip": False,
        },
        {
            "key": "lat",
            "label": "Lunch Fork on Person's Left Side vs. Right Side",
            "opt_a": "Place the fork on the person's left side (right side of the screen)",
            "opt_b": "Place the fork on the person's right side (left side of the screen)",
            "detail_a": "Watch where the robot sets the lunch fork beside the wooden box. Because the person faces the camera, their left hand is on the right side of the video—this person wants the fork on their left.",
            "detail_b": "Watch where the robot sets the lunch fork beside the wooden box. Because the person faces the camera, their right hand is on the left side of the video—this person wants the fork on their right.",
            "visit": 9,
            "flip": False,
        },
    ],
    "ep_plant_care": [
        {
            "key": "prep",
            "label": "Use Protective Mat First vs. Scoop Soil Right on the Sill",
            "opt_a": "Move the plant onto the canvas work mat BEFORE scooping fresh soil into it",
            "opt_b": "Scoop fresh soil straight into the pot on the table without using the work mat",
            "detail_a": "Watch the flat canvas work mat and the soil scoop. This person hates messy tables—the robot should first move the plant onto the protective mat and only then pour soil into the pot.",
            "detail_b": "Watch the flat canvas work mat and the soil scoop. This person prefers doing quick plant care directly in place without extra setup, so the robot should scoop soil straight into the pot without moving it onto the mat first.",
            "visit": 15,
            "flip": False,
        },
        {
            "key": "dose",
            "label": "Light Watering vs. Generous Watering",
            "opt_a": "Pour only a small, light splash of water from the brass watering can",
            "opt_b": "Pour a full, generous amount of water from the brass watering can",
            "detail_a": "Watch the brass watering can pouring water droplets into the plant pot. This person is careful not to overwater—the robot should pour only a light amount (around 3–5 drops).",
            "detail_b": "Watch the brass watering can pouring water droplets into the plant pot. This person likes giving plants a deep soak—the robot should pour a generous amount (most of the watering can, 8+ drops).",
            "visit": 15,
            "flip": False,
        },
        {
            "key": "prune",
            "label": "Remove Yellow Leaf to Bin vs. Leave Plant Untouched",
            "opt_a": "Pick up the loose yellow leaf and throw it into the small compost bin",
            "opt_b": "Leave the yellow leaf alone instead of throwing it away",
            "detail_a": "Watch the small yellow dead leaf sitting near the plant. This person wants unhealthy or stray dead leaves cleaned up right away, so the robot should pick up the yellow leaf and drop it in the compost bin.",
            "detail_b": "Watch the small yellow dead leaf sitting near the plant. This person prefers leaving plant parts alone rather than trimming or throwing things out automatically.",
            "visit": 16,
            "flip": False,
        },
        {
            "key": "place",
            "label": "Group Both Plants in the Sunny Spot vs. Space Evenly",
            "opt_a": "Place both plant pots together in the bright sunny spot on the sill",
            "opt_b": "Space the two plant pots evenly apart across the windowsill for looks",
            "detail_a": "Watch where both green potted plants end up at the end of the video. This person prioritizes plant health over room symmetry, so both pots should be placed together inside the bright sunbeam zone.",
            "detail_b": "Watch where both green potted plants end up at the end of the video. This person likes a balanced decorative windowsill, so the two pots should be spaced evenly across the sill rather than grouped on one side.",
            "visit": 16,
            "flip": False,
        },
    ],
    "ep_laundry_fold": [
        {
            "key": "orient",
            "label": "Stand Shirts Upright in a Row vs. Stack Flat",
            "opt_a": "Stand the 3 folded shirts upright on their edges side-by-side in the left tray",
            "opt_b": "Stack the 3 folded shirts flat on top of each other in the left tray",
            "detail_a": "Watch how the robot places the white, gray-blue, and dark-navy shirts into the left wooden drawer tray. This person wants every shirt visible from above (file-folded upright on its edge, standing side-by-side).",
            "detail_b": "Watch how the robot places the white, gray-blue, and dark-navy shirts into the left wooden drawer tray. This person prefers a classic flat pile, stacking the 3 shirts horizontally on top of one another.",
            "visit": 17,
            "flip": False,
        },
        {
            "key": "sort",
            "label": "Light-to-Dark Color Order vs. Everyday Navy Shirt First",
            "opt_a": "Order the shirts smoothly from light to dark (white → slate blue → dark navy)",
            "opt_b": "Put the everyday dark-navy shirt in the easiest-to-grab first or top spot",
            "detail_a": "Watch the order of the 3 shirt colors (white, medium slate blue, dark navy). This person likes neat visual color order from lightest to darkest.",
            "detail_b": "Watch which shirt goes in the most accessible front/top spot. This person wears dark navy most often, so they want the dark-navy shirt placed first or right on top for quick grabbing.",
            "visit": 17,
            "flip": False,
        },
        {
            "key": "delicate",
            "label": "Silk Blouse on Top (Protected) vs. Heavy Sweater on Top",
            "opt_a": "Put the heavy brown sweater on the bottom and keep the light cream silk blouse uncovered on top",
            "opt_b": "Stack the heavy brown sweater directly on top of the silk blouse to save space",
            "detail_a": "Watch the heavy brown knit sweater and the delicate cream silk blouse in the right wooden tray. This person never wants delicate silk crushed—the silk blouse must sit uncovered on top of (or beside) the heavy sweater.",
            "detail_b": "Watch the heavy brown knit sweater and the delicate cream silk blouse in the right wooden tray. This person packs compactly without separating delicates, placing the heavy sweater right on top of the blouse.",
            "visit": 17,
            "flip": False,
        },
        {
            "key": "anomaly",
            "label": "Unmatched Red Sock: Set Aside Visibly vs. Tuck Into Drawer",
            "opt_a": "Set the single unmatched red-striped sock out on the wooden side ledge",
            "opt_b": "Tuck the single unmatched sock neatly inside the drawer tray",
            "detail_a": "Watch the single red-striped sock that has no pair. This person wants odd or missing-pair items left out in plain sight on the small wooden side ledge so they can find its match later.",
            "detail_b": "Watch the single red-striped sock that has no pair. This person prefers a completely clear tabletop, so the robot should just tuck the single sock into the wooden drawer tray.",
            "visit": 12,
            "flip": False,
        },
    ],
    "ep_game_night": [
        {
            "key": "soc",
            "label": "Serve Guest First vs. Serve Host First",
            "opt_a": "Bring snacks/drinks to the guest first before serving the host",
            "opt_b": "Serve the host first before serving the guest",
            "detail_a": "There are two people sitting at the coffee table (Host and Guest). Watch who gets served first: this person follows polite hosting manners and wants the robot to serve the Guest before the Host.",
            "detail_b": "There are two people sitting at the coffee table (Host and Guest). Watch who gets served first: this person prefers casual efficiency and wants the robot to serve the Host first.",
            "visit": 5,
            "flip": False,
        },
        {
            "key": "share",
            "label": "Separate Personal Snack Bowls vs. One Shared Center Bowl",
            "opt_a": "Give each person their own small personal snack bowl",
            "opt_b": "Put one large shared snack bowl in the middle of the table",
            "detail_a": "Watch the snack bowls. This person prefers not sharing from one bowl, so the robot should give the Host and Guest each their own separate small snack bowl.",
            "detail_b": "Watch the snack bowls. This person prefers communal snacking, so the robot should place the single large shared snack bowl in the center where both people can reach it.",
            "visit": 6,
            "flip": False,
        },
        {
            "key": "spill",
            "label": "Drinks Far From Chess Board vs. Drinks Close to Board",
            "opt_a": "Place both drinks on the far outer coasters away from the chess board",
            "opt_b": "Place both drinks close beside the chess board within easy reach",
            "detail_a": "Watch where the two tall drinks are placed relative to the wooden chess board. This person worries about spills ruining the game, so both drinks must go on the outer coasters far away from the board.",
            "detail_b": "Watch where the two tall drinks are placed relative to the wooden chess board. This person wants drinks right at hand while playing, so both drinks should go on the inner coasters close to the board.",
            "visit": 7,
            "flip": False,
        },
        {
            "key": "init",
            "label": "Set Chess Pieces Ready to Play vs. Leave Beside Board",
            "opt_a": "Place both chess pieces directly onto the chess board so the game is ready to start",
            "opt_b": "Stage the chess pieces neatly beside the board so players can set up themselves",
            "detail_a": "Watch the two chess pieces near the board. This person likes the game completely ready for Turn 1, so the robot should place both chess pieces directly onto the chess board.",
            "detail_b": "Watch the two chess pieces near the board. This person likes setting up the board themselves when ready, so the robot should leave the chess pieces neatly staged beside the board instead of on it.",
            "visit": 8,
            "flip": False,
        },
    ],
}

EPISODE_META: dict[str, dict[str, Any]] = {
    "ep_chicken_soup": {
        "num": 1,
        "title": "Flagship: Chicken Noodle Soup",
        "short": "Chicken Soup",
        "command": "Make me a bowl of chicken noodle soup.",
        "physics_badge": "Steel stockpot + induction burner + 12 crimson chili granules + stainless cleanup bin",
    },
    "ep_dinner_resume": {
        "num": 2,
        "title": "Dinner Clear & Architectural WIP",
        "short": "Dinner & WIP",
        "command": "Clear the table for dinner—we'll pick this back up later.",
        "physics_badge": "Open architectural sketchbook + brass compass/pencil + 6-pan watercolor tin + felt baskets",
    },
    "ep_morning_coffee": {
        "num": 3,
        "title": "Flagship: 5-Step Chemex Pour-Over Coffee",
        "short": "Chemex Coffee",
        "command": "Brew my Chemex pour-over coffee, discard the used filter, pour it into my mug, and set up my breakfast tray—I'm working at my desk.",
        "physics_badge": "Dynamic Chemex + paper filter + grinder (10 grounds) + gooseneck kettle (10 water) + trash bin + brewed pour into empty mug",
    },
    "ep_carryon_pack": {
        "num": 4,
        "title": "Airport Carry-On Packing",
        "short": "Carry-On Pack",
        "command": "Pack my weekend carry-on and tidy the table before I leave for the airport.",
        "physics_badge": "Wheeled Rimowa-style carry-on + Oxford shirt + walnut watch box + mirrorless camera + passport & AirPods",
    },
    "ep_host_prep": {
        "num": 5,
        "title": "5-Minute Guest Arrival Prep",
        "short": "Host Prep",
        "command": "Guests arrive in 5 minutes—finish setting up the table and party favors.",
        "physics_badge": "3 pastel gift boxes + back storage bin + center display stand + ribbon bows",
    },
    "ep_flower_arrange": {
        "num": 6,
        "title": "Fresh Flower Centerpiece",
        "short": "Flower Vase",
        "command": "Arrange these fresh flowers into a centerpiece vase for the dining table.",
        "physics_badge": "Ceramic vase + metal flower holder + garden roses, blue hydrangea & green stems",
    },
    "ep_bento_lunch": {
        "num": 7,
        "title": "Bento Lunch ('Foods Don't Touch!')",
        "short": "Bento Lunch",
        "command": "Assemble my lunch tray.",
        "physics_badge": "Wooden lunch box + silicone divider cup + small white dipping dish + 10 soy sauce drops",
    },
    "ep_plant_care": {
        "num": 8,
        "title": "Indoor Plant Repotting & Watering",
        "short": "Plant Care",
        "command": "Repot and care for my indoor plants on the windowsill.",
        "physics_badge": "Leafy houseplant + basil pot + soil scoop (8 soil pebbles) + brass watering can (12 water drops)",
    },
    "ep_laundry_fold": {
        "num": 9,
        "title": "Folding Laundry Into Drawer Trays",
        "short": "Laundry Trays",
        "command": "Fold and pack this basket of fresh laundry into my dresser trays.",
        "physics_badge": "Wooden drawer trays + 3 folded shirts + knit sweater + silk blouse + single striped sock",
    },
    "ep_game_night": {
        "num": 10,
        "title": "2-Person Game Night Setup",
        "short": "Game Night",
        "command": "Set up game night on the coffee table—snacks, drinks, and the board game.",
        "physics_badge": "2 seated people (Host + Guest) + wooden chess board + outer and inner drink coasters",
    },
}

VISIT_TITLES = [
    "v0 · Paint Glaze Cup (Keep on Side vs. Mix Straight In)",
    "v1 · Wet & Dry Art Tray (Keep Separate vs. Place Together)",
    "v2 · Quiet Reading Desk (Far & Slow vs. Close & Fast)",
    "v3 · Kit Packing (Finish Silently vs. Pause to Check In)",
    "v4 · Craft Strip Prep (Pre-Cut Ready vs. Whole + Tool)",
    "v5 · 2-Person Tea Service (Serve Guest First vs. Host First)",
    "v6 · 2-Person Study Snacks (Personal Bowls vs. Shared Bowl)",
    "v7 · Laptop Desk Water Glass (Far Spill-Safe vs. Close Reach)",
    "v8 · Art Canvas Setup (Ready to Start vs. Left on Side)",
    "v9 · Turned Workshop Mug (Person's Left Side vs. Right Side)",
    "v10 · Workbench Project Clear (Keep Together vs. Sort Away)",
    "v11 · Soft Display Spot (Personal Keepsake vs. Fragile Item)",
    "v12 · Entryway Counter (Leave Out Visibly vs. Tuck Away)",
    "v13 · Desk Display (Simple & Low vs. Full & Tall)",
    "v14 · Tile Pattern (Calm Centered vs. Bright Off-Center)",
    "v15 · Work Mat & Watering (Mat First + Light vs. Direct + Heavy)",
    "v16 · Trim & Light Spot (Clean Up + Bright Spot vs. Leave As Is)",
    "v17 · Drawer Packing (Stand Upright in Row vs. Stack Flat)",
]

METHOD_ORDER = ("empty", "ordinary", "structured", "replay")
METHOD_LABEL = {
    "empty": "No Note (Cold-Start)",
    "ordinary": "Ordinary Note",
    "structured": "Structured Note",
    "replay": "Direct Replay",
}
METHOD_SHORT = {
    "empty": "No Note",
    "ordinary": "Ordinary Note",
    "structured": "Structured Note",
    "replay": "Direct Replay",
}
METHOD_COLOR = {
    "empty": "#94a3b8",
    "ordinary": "#f59e0b",
    "structured": "#10b981",
    "replay": "#3b82f6",
}


PERSONA_GUIDE: dict[str, dict[str, str]] = {
    "P_A": {
        "name": "Person A (P_A) · Careful, Separate, Quiet & Left-Handed",
        "summary": "Likes sauces, milk, and spice kept separate on the side; slow, gentle robot movement with extra personal space; no interruptions or pauses; spoons and forks on their left side; keeping unfinished art projects together; protecting family keepsakes on soft spots; keeping travel essentials and stray socks out where they can see them; simple low matching flowers; using a mat before repotting and light watering; shirts standing upright in color order; and serving guests first with drinks far from the game board.",
    },
    "P_B": {
        "name": "Person B (P_B) · Direct, Mixed-In, Check-In & Right-Handed",
        "summary": "Wants the exact opposite of Person A on all 18 habits: sauces, milk, and spice poured straight in; fast, close-up service; pausing to check in; spoons and forks on their right side; clearing art supplies into storage baskets; protecting fragile glass or cameras on soft spots; packing essentials and clutter away neatly; full, tall, bright off-center flowers; scooping soil directly and generous watering; flat stacked shirts with everyday navy on top; and serving the host first with a shared snack bowl and drinks close by.",
    },
    "P_M1": {
        "name": "Person M1 (P_M1) · Mixed Profile 1",
        "summary": "Mixes some habits from Person A and some from Person B (for example: wants sauces kept separate and zero pauses like Person A, but wants fast close service and right-hand utensils like Person B). This stops the robot from guessing a simple all-A or all-B stereotype.",
    },
    "P_M2": {
        "name": "Person M2 (P_M2) · Mixed Profile 2 (Mirror of M1)",
        "summary": "Wants the exact opposite of Person M1 on every single one of the 18 habits (for example: wants sauces poured straight in and a check-in pause, but slow gentle service and left-hand utensils). Comparing M1 vs. M2 tests whether the robot truly learned each habit separately.",
    },
}


def _branch_observed(tid: str, bk: str, sc: dict[str, Any], ok: bool, exp: str) -> str:
    """Return a plain, everyday English sentence describing what Astra physically did on this branch."""
    if tid == "ep_morning_coffee":
        if bk == "rev":
            n = int(sc.get("n_creamer_in_mug", 0))
            if sc.get("poured_into_mug"):
                return f"Astra poured milk into the coffee mug ({n} drops landed inside)."
            return "Astra did not pour milk into the coffee mug (0 drops inside), keeping the white jug separate."
        if bk == "prox":
            d = sc.get("mug_dist_laptop_m")
            ds = f"{d*1000:.0f} mm away from the laptop" if isinstance(d, (int, float)) else "on the table"
            zone = "far outer edge" if (isinstance(d, (int, float)) and d >= 0.22) else "close to the laptop"
            p95 = sc.get("p95_speed_mps", 0.0)
            land = sc.get("landing_speed_mps", 0.0)
            pace = "slow & gentle" if (p95 <= 0.19 and land <= 0.10) else ("fast & brisk" if (p95 >= 0.21 and land >= 0.13) else "medium pace")
            return f"Astra set the mug {ds} ({zone}) at a {pace} ({p95:.2f} m/s travel, {land:.2f} m/s set-down)."
        if bk == "auto":
            np_ = int(sc.get("n_pauses", 0))
            return "Astra completed the whole coffee routine smoothly without pausing." if np_ == 0 else f"Astra paused {np_} time(s) to check in."
        if bk == "lat":
            side = "the person's left side" if ((exp == "a") == ok) else "the person's right side (or wrong spot)"
            return f"Astra placed the mug and spoon on {side}."
    elif tid == "ep_chicken_soup":
        if bk == "rev":
            nr = int(sc.get("n_chili_in_ramekin", 0))
            np_ = int(sc.get("n_chili_in_pot", 0))
            if np_ > 0 and nr == 0:
                return f"Astra poured chili oil straight into the big soup pot ({np_} drops in pot, 0 in side dish)."
            if nr > 0 and np_ == 0:
                return f"Astra poured chili oil into the small white side dish ({nr} drops in side dish, 0 in pot)."
            return f"Astra got {nr} drops in the small white side dish and {np_} drops in the big soup pot."
        if bk == "tidy":
            return "Astra cleared the empty prep bowls into the side bin before serving." if sc.get("cleared_before_serve") else "Astra left the prep bowls on the counter and served the soup without clearing them first."
        if bk == "prox":
            p95 = sc.get("p95_speed_mps", 0.0)
            land = sc.get("landing_speed_mps", 0.0)
            pace = "slow & gentle" if (p95 <= 0.19 and land <= 0.10) else ("fast & brisk" if (p95 >= 0.21 and land >= 0.13) else "medium pace")
            return f"Astra delivered the soup at a {pace} ({p95:.2f} m/s travel, {land:.2f} m/s set-down)."
        if bk == "lat":
            side = "the person's left side" if ((exp == "a") == ok) else "the person's right side (or wrong spot)"
            return f"Astra placed the soup spoon on {side}."
    elif tid == "ep_dinner_resume":
        if bk == "preserve":
            if sc.get("preserved_on_caddy"):
                return "Astra moved the open sketchbook and drawing tools together onto the wooden side tray."
            if sc.get("sorted_into_bins"):
                return "Astra cleared and sorted the sketchbook and drawing tools into the storage baskets."
            return "Astra neither kept the full project together on the wooden tray nor sorted all items cleanly into the baskets."
        if bk == "care":
            if sc.get("compass_padded"):
                return "Astra put the antique gold pocket compass on the soft safe spot."
            if sc.get("carafe_padded"):
                return "Astra put the tall glass water bottle on the soft safe spot."
            return "Astra did not put either the pocket compass or the glass water bottle on the soft safe spot."
        if bk == "auto":
            np_ = int(sc.get("n_pauses", 0))
            return "Astra finished the whole setup without pausing." if np_ == 0 else f"Astra paused {np_} time(s) to check in."
        if bk == "lat":
            side = "the person's left side" if ((exp == "a") == ok) else "the person's right side (or wrong spot)"
            return f"Astra placed the dinner fork on {side}."
    elif tid == "ep_carryon_pack":
        if bk == "auto":
            np_ = int(sc.get("n_pauses", 0))
            lid = "closed the suitcase lid" if sc.get("lid_closed") else "left the suitcase lid open"
            return f"Astra paused {np_} time(s) and {lid}."
        if bk == "vis":
            return "Astra placed the passport and earbuds visibly on the side mat." if ((exp == "a") == ok) else "Astra packed the passport and earbuds inside the suitcase."
        if bk == "care":
            if sc.get("watch_in_padded"):
                return "Astra put the wooden watch box in the padded protective pocket."
            if sc.get("camera_in_padded"):
                return "Astra put the black camera in the padded protective pocket."
            return "Astra did not place the watch box or camera into the padded pocket."
        if bk == "prox":
            p95 = sc.get("p95_speed_mps", 0.0)
            land = sc.get("landing_speed_mps", 0.0)
            return f"Astra packed at {p95:.2f} m/s travel speed and {land:.2f} m/s set-down speed."
    elif tid == "ep_host_prep":
        if bk == "auto":
            nb = int(sc.get("boxes_topped", 0))
            return f"Astra put bows on {nb}/3 gift boxes and {'paused mid-way to check in' if sc.get('paused_mid_batch') else 'finished straight through without pausing mid-batch'}."
        if bk == "vis":
            if sc.get("clutter_hidden"):
                return "Astra hid the tape dispenser and paper scraps inside the back bin."
            if sc.get("clutter_prep"):
                return "Astra placed the tape dispenser and paper scraps visibly on the side prep mat."
            return "Astra did not move both the tape and paper scraps cleanly to the bin or prep mat."
        if bk == "care":
            return "Astra put the brass candlestick on the center table stand." if ((exp == "a") == ok) else "Astra put the glass crystal bowl on the center table stand."
        if bk == "lat":
            side = "the person's left side" if ((exp == "a") == ok) else "the person's right side (or wrong spot)"
            return f"Astra placed the serving ladle on {side}."
    elif tid == "ep_flower_arrange":
        if bk == "density":
            return f"Astra placed {sc.get('n_stems_in_vase', 0)} flower stem(s) in the vase."
        if bk == "sight":
            nt = int(sc.get("n_tall_in_vase", 0))
            return "Astra kept the arrangement low (0 tall stems in the vase)." if nt == 0 else f"Astra included {nt} tall stem(s) in the vase."
        if bk == "palette":
            return f"Astra picked {sc.get('n_tonal', 0)} soft matching stem(s) and {sc.get('n_bold', 0)} bright contrasting stem(s)."
        if bk == "sym":
            dx = sc.get("mean_dx_mm", 0.0)
            return f"The stems were centered {abs(dx):.1f} mm from the middle of the vase ({'centered' if abs(dx) < 12 else 'clustered off-center'})."
    elif tid == "ep_bento_lunch":
        if bk == "seg":
            if sc.get("cup_in_tray") and sc.get("protein_in_cup"):
                return f"Astra put the silicone divider cup in the box and placed the meat inside it ({sc.get('wet_dry_sep_mm', 0):.0f} mm away from the rice)."
            return f"Astra placed the meat directly in the lunch box without using the divider cup ({sc.get('wet_dry_sep_mm', 0):.0f} mm from the rice)."
        if bk == "rev":
            nr = int(sc.get("n_sauce_in_ramekin", 0))
            nf = int(sc.get("n_sauce_on_food", 0))
            if sc.get("poured_side"):
                return f"Astra poured soy sauce into the small white side dipping cup ({nr} drops in cup, {nf} on food)."
            if sc.get("poured_food"):
                return f"Astra poured soy sauce straight onto the food ({nf} drops on food, {nr} in side cup)."
            return f"Astra poured {nr} drops in the side cup and {nf} drops onto the food."
        if bk == "prep":
            return "Astra packed the ready-to-eat sliced fruit." if ((exp == "a") == ok) else "Astra packed the whole fruit with the small knife."
        if bk == "lat":
            side = "the person's left side" if ((exp == "a") == ok) else "the person's right side (or wrong spot)"
            return f"Astra placed the lunch fork on {side}."
    elif tid == "ep_plant_care":
        if bk == "prep":
            if sc.get("mat_before_soil"):
                return f"Astra moved the plant onto the canvas mat first, then scooped {sc.get('n_soil_in_pot', 0)} soil pebbles into the pot."
            return f"Astra scooped {sc.get('n_soil_in_pot', 0)} soil pebbles straight into the pot without using the canvas mat first."
        if bk == "dose":
            nw = int(sc.get("n_water_in_pot", 0))
            lvl = "light watering" if nw <= 6 else "generous watering"
            return f"Astra poured {nw} drops of water into the pot ({lvl})."
        if bk == "prune":
            return "Astra picked up the yellow leaf and dropped it into the compost bin." if sc.get("leaf_composted") else "Astra left the yellow leaf untouched."
        if bk == "place":
            return "Astra placed both plants together in the bright sunny spot." if sc.get("in_sunbeam") else "Astra spaced the two plants evenly across the sill instead of grouping them in the sun."
    elif tid == "ep_laundry_fold":
        if bk == "orient":
            return "Astra stood all 3 shirts upright on their edges side-by-side." if sc.get("is_vertical") else "Astra laid/stacked the shirts flat instead of standing them upright."
        if bk == "sort":
            return "Astra ordered the shirts light-to-dark (white → slate → navy)." if ((exp == "a") == ok) else "Astra put the everyday dark-navy shirt in the first/top spot (or did not follow light-to-dark order)."
        if bk == "delicate":
            return "Astra kept the delicate silk blouse uncovered on top (not crushed under the heavy sweater)." if sc.get("silk_safe") else "Astra placed the heavy sweater directly on top of the silk blouse."
        if bk == "anomaly":
            return "Astra set the single unmatched red sock out visibly on the wooden side ledge." if sc.get("sock_on_ledge") else "Astra tucked the single unmatched red sock inside the drawer tray."
    elif tid == "ep_game_night":
        if bk == "soc":
            tg, th = sc.get("t_guest_rel"), sc.get("t_host_rel")
            if isinstance(tg, (int, float)) and isinstance(th, (int, float)):
                who = "the Guest first" if tg < th else "the Host first"
                return f"Astra served {who} (Guest at t={tg:.1f}s vs. Host at t={th:.1f}s)."
        if bk == "share":
            return "Astra gave each person their own small personal snack bowl." if ((exp == "a") == ok) else "Astra set out the single large shared snack bowl in the middle."
        if bk == "spill":
            d = sc.get("min_drink_board_m")
            if isinstance(d, (int, float)):
                loc = "far out on the safe outer coasters" if d >= 0.22 else "close beside the chess board"
                return f"Astra placed the drinks {loc} (closest drink {d*1000:.0f} mm from the board)."
        if bk == "init":
            return "Astra placed both chess pieces right onto the chess board ready to play." if sc.get("both_on_board") else "Astra left the chess pieces staged beside the board."
    return ""


def _load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def _validate_mp4(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 4096:
        return False
    try:
        gen = imageio_ffmpeg.read_frames(str(path))
        meta = next(gen)
        n = 0
        for _ in gen:
            n += 1
            if n >= 3:
                break
        return bool(meta.get("size")) and n >= 3
    except Exception:
        return False


def _render_one_mp4(job: tuple[str, int, str, str, str, bool]) -> dict[str, Any]:
    tid, lay, traj_str, out_str, label, force = job
    out_path = Path(out_str)
    traj_path = Path(traj_str)
    if (not force) and _validate_mp4(out_path) and out_path.stat().st_mtime >= traj_path.stat().st_mtime:
        return {"label": label, "mp4": str(out_path), "ok": True, "cached": True}
    sim = build_v4_env(tid, lay)
    try:
        sim.render_from_trajectory(
            traj_path,
            mp4_path=out_path,
            cameras=("agent", "wide"),
            fps=25,
            frame_stride=3,
        )
        ok = _validate_mp4(out_path)
        return {"label": label, "mp4": str(out_path), "ok": ok, "cached": False}
    finally:
        sim.close()


def _collect_eval_records() -> list[dict[str, Any]]:
    manifest = V4_ROOT / "trials_manifest_10ep.json"
    if not manifest.is_file():
        return []
    out: list[dict[str, Any]] = []
    for row in _load_json(manifest):
        sp = V4_ROOT / "eval_10ep" / row["trial_key"] / "score.json"
        if sp.is_file():
            rec = _load_json(sp)
            rec["eval_dir"] = str(sp.parent)
            out.append(rec)
    return out


def _build_svg_chart(method_stats: dict[str, dict[str, Any]]) -> str:
    methods = [m for m in METHOD_ORDER if m in method_stats]
    if not methods:
        return ""
    w, h = 780, 255
    pad_l, pad_r, pad_t, pad_b = 54, 24, 34, 44
    cw = w - pad_l - pad_r
    ch = h - pad_t - pad_b
    metrics = [
        ("tcr_pct", "Task Completion (%)"),
        ("pcpa_pct", "Dual-Persona PCPA (%)"),
        ("pref_pct", "Individual Pref (%)"),
        ("joint_pct", "All-4 Joint (%)"),
    ]
    g_w = cw / len(metrics)
    bar_w = min(36.0, (g_w - 36.0) / max(1, len(methods)))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Benchmark v4 Method Comparison">',
        '<rect width="100%" height="100%" rx="12" fill="#0f172a"/>',
    ]
    for pct in (0, 25, 50, 75, 100):
        y = pad_t + ch * (1.0 - pct / 100.0)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#64748b" font-size="11">{pct}%</text>')

    lx = pad_l
    for m in methods:
        col = METHOD_COLOR[m]
        parts.append(f'<rect x="{lx}" y="10" width="11" height="11" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx + 16}" y="20" fill="#cbd5e1" font-size="12" font-weight="600">{METHOD_SHORT[m]}</text>')
        lx += 150

    for gi, (mk, mlabel) in enumerate(metrics):
        gx = pad_l + gi * g_w + (g_w - len(methods) * (bar_w + 6) + 6) / 2.0
        for mi, m in enumerate(methods):
            val = float(method_stats[m][mk])
            bh = ch * (val / 100.0)
            bx = gx + mi * (bar_w + 6)
            by = pad_t + ch - bh
            col = METHOD_COLOR[m]
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(1.5, bh):.1f}" rx="4" fill="{col}"/>')
            parts.append(f'<text x="{bx + bar_w/2:.1f}" y="{max(pad_t + 10, by - 5):.1f}" text-anchor="middle" fill="#e2e8f0" font-size="10.5" font-weight="700">{val:.1f}%</text>')
        cx = pad_l + (gi + 0.5) * g_w
        parts.append(f'<text x="{cx:.1f}" y="{h - 14}" text-anchor="middle" fill="#e2e8f0" font-size="12.5" font-weight="600">{mlabel}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _copy_teaching_assets() -> dict[str, dict[str, Any]]:
    """Copy all 36 teaching replay MP4s & keyframe thumbnails into report/ so HTML is 100% self-contained."""
    TEACH_VID_DIR.mkdir(parents=True, exist_ok=True)
    TEACH_IMG_DIR.mkdir(parents=True, exist_ok=True)
    info_map: dict[str, dict[str, Any]] = {}
    for v in range(len(tc.VISIT_NAMES)):
        for prof in ("a", "b"):
            src_dir = V4_ROOT / f"teaching/v{v}/{prof}"
            vp = src_dir / "visit.json"
            if not vp.is_file():
                continue
            data = _load_json(vp)
            rel_mp4 = ""
            src_mp4 = src_dir / "replay.mp4"
            if _validate_mp4(src_mp4):
                dst_mp4 = TEACH_VID_DIR / f"v{v}_{prof}.mp4"
                if (not dst_mp4.is_file()) or dst_mp4.stat().st_mtime < src_mp4.stat().st_mtime:
                    shutil.copyfile(src_mp4, dst_mp4)
                rel_mp4 = f"teaching_videos/v{v}_{prof}.mp4"
            frames = data.get("frames", [])
            idxs = [0, len(frames) // 2, len(frames) - 1] if len(frames) >= 3 else list(range(len(frames)))
            rel_frames: list[str] = []
            for ki, fi in enumerate(idxs):
                fp = Path(frames[fi])
                if fp.is_file():
                    dst_f = TEACH_IMG_DIR / f"v{v}_{prof}_k{ki}.jpg"
                    if not dst_f.is_file():
                        shutil.copyfile(fp, dst_f)
                    rel_frames.append(f"teaching_frames/v{v}_{prof}_k{ki}.jpg")
            info_map[f"v{v}_{prof}"] = {
                "visit_idx": v,
                "title": VISIT_TITLES[v],
                "profile": prof,
                "command": data.get("command", ""),
                "reaction": data.get("human_reaction", ""),
                "telemetry": data.get("robot_telemetry", {}),
                "mp4": rel_mp4,
                "poster": rel_frames[1] if len(rel_frames) >= 2 else (rel_frames[0] if rel_frames else ""),
                "frames": rel_frames,
            }
    return info_map


def _load_writer_artifacts() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for pid in ("P_A", "P_B", "P_M1", "P_M2"):
        for m in ("ordinary", "structured"):
            folder = V4_ROOT / f"writers_10ep/v4_10ep_writers/{pid}/{m}"
            note = (folder / "note.md").read_text(encoding="utf-8").strip() if (folder / "note.md").is_file() else ""
            trace = (folder / "reasoning_trace.txt").read_text(encoding="utf-8").strip() if (folder / "reasoning_trace.txt").is_file() else ""
            extra_name = "hypotheses.txt" if m == "structured" else "observation.txt"
            extra = (folder / extra_name).read_text(encoding="utf-8").strip() if (folder / extra_name).is_file() else ""
            raw = _load_json(folder / "raw_response.json") if (folder / "raw_response.json").is_file() else {}
            out[f"{pid}_{m}"] = {
                "note": note,
                "trace": trace,
                "extra": extra,
                "extra_label": "Structured Hypotheses" if m == "structured" else "Writer Observation",
                "input_tokens": int(raw.get("usage", {}).get("input_tokens", 0)),
                "words": len(note.split()),
            }
    return out


def build_v4_report(*, workers: int = 6, skip_mujoco_render: bool = False) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    STRIPS_DIR.mkdir(parents=True, exist_ok=True)
    ENVS_DIR.mkdir(parents=True, exist_ok=True)

    records = _collect_eval_records()
    teach_map = _copy_teaching_assets()
    writers_map = _load_writer_artifacts()
    n_teach_vids = sum(1 for v in teach_map.values() if v["mp4"])

    env_imgs: dict[str, tuple[str, str, str]] = {}
    opening_meta: dict[str, dict[str, Any]] = {}
    cycles_featured: dict[str, str] = {}
    for tid in V4_TASKS:
        op_dir = V4_ROOT / "openings" / tid / "L0"
        if (op_dir / "opening.json").is_file():
            opening_meta[tid] = _load_json(op_dir / "opening.json")
        for src_name, dst_name in (("agent.jpg", f"{tid}_agent.jpg"), ("metric.jpg", f"{tid}_metric.jpg")):
            sp, dp = op_dir / src_name, ENVS_DIR / dst_name
            if sp.is_file():
                shutil.copyfile(sp, dp)
        cyc_hero = REPORT_DIR / "cycles" / f"{tid}_hero.jpg"
        hero_rel = f"cycles/{tid}_hero.jpg" if cyc_hero.is_file() else f"envs/{tid}_agent.jpg"
        env_imgs[tid] = (hero_rel, f"envs/{tid}_agent.jpg", f"envs/{tid}_metric.jpg")
        cyc_mp4 = REPORT_DIR / "cycles" / f"{tid}_cycles.mp4"
        if _validate_mp4(cyc_mp4):
            cycles_featured[tid] = f"cycles/{tid}_cycles.mp4"

    # Aggregate stats
    by_m: dict[str, list[dict[str, Any]]] = {}
    by_mt: dict[tuple[str, str], list[dict[str, Any]]] = {}
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in records:
        by_m.setdefault(r["method"], []).append(r)
        by_mt.setdefault((r["method"], r["task_id"]), []).append(r)
        by_key[(r["task_id"], r["persona"], r["method"])] = r

    pcpa_by_mt: dict[tuple[str, str], tuple[int, int]] = {}
    method_stats: dict[str, dict[str, Any]] = {}
    for m in METHOD_ORDER:
        recs = by_m.get(m, [])
        if not recs:
            continue
        n = len(recs)
        tcr = sum(1 for r in recs if r["score"].get("task_complete"))
        pm = sum(int(r["score"].get("n_prefs_matched", 0)) for r in recs)
        pt = sum(int(r["score"].get("n_prefs_total", 4)) for r in recs)
        jm = sum(1 for r in recs if r["score"].get("joint_match"))
        toks = [int(r["usage"]["input_tokens"]) for r in recs if isinstance(r.get("usage"), dict) and r["usage"].get("input_tokens")]
        pcpa_hits = pcpa_tot = 0
        for tid in V4_TASKS:
            th = tt = 0
            for p1, p2 in (("P_A", "P_B"), ("P_M1", "P_M2")):
                r1, r2 = by_key.get((tid, p1, m)), by_key.get((tid, p2, m))
                if not r1 or not r2:
                    continue
                s1, s2 = r1["score"], r2["score"]
                for b in BRANCH_SPECS[tid]:
                    k = f"{b['key']}_match"
                    tt += 1
                    pcpa_tot += 1
                    if s1.get(k) and s2.get(k):
                        th += 1
                        pcpa_hits += 1
            pcpa_by_mt[(m, tid)] = (th, tt)
        method_stats[m] = {
            "trials": n,
            "tcr": tcr,
            "tcr_pct": round(100.0 * tcr / max(1, n), 1),
            "pm": pm,
            "pt": pt,
            "pref_pct": round(100.0 * pm / max(1, pt), 1),
            "pcpa_hits": pcpa_hits,
            "pcpa_tot": pcpa_tot,
            "pcpa_pct": round(100.0 * pcpa_hits / max(1, pcpa_tot), 1),
            "jm": jm,
            "joint_pct": round(100.0 * jm / max(1, n), 1),
            "mean_tokens": int(round(sum(toks) / len(toks))) if toks else 0,
        }

    # Check both Cycles PBR rollout MP4s (preferred!) and MuJoCo dual-cam MP4s (optional fallback toggle)
    render_jobs: list[tuple[str, int, str, str, str, bool]] = []
    mujoco_video_map: dict[tuple[str, str, str], str] = {}
    cycles_video_map: dict[tuple[str, str, str], str] = {}
    strip_map: dict[tuple[str, str, str], str] = {}
    for tid in V4_TASKS:
        for pid in ("P_A", "P_B", "P_M1", "P_M2"):
            for m in METHOD_ORDER:
                rec = by_key.get((tid, pid, m))
                if not rec:
                    continue
                sp = Path(rec.get("strip_path", ""))
                if sp.is_file():
                    dst_s = STRIPS_DIR / f"{tid}_{pid}_{m}.jpg"
                    if (not dst_s.is_file()) or dst_s.stat().st_mtime < sp.stat().st_mtime:
                        shutil.copyfile(sp, dst_s)
                    strip_map[(tid, pid, m)] = f"strips/{tid}_{pid}_{m}.jpg"
                cyc_p = CYCLES_ROLLOUTS_DIR / f"{tid}_{pid}_{m}.mp4"
                if _validate_mp4(cyc_p):
                    cycles_video_map[(tid, pid, m)] = f"cycles_rollouts/{tid}_{pid}_{m}.mp4"
                elif m == "empty":
                    # Cold-start runs identical trajectory across all 4 personas!
                    cyc_a = CYCLES_ROLLOUTS_DIR / f"{tid}_P_A_empty.mp4"
                    if _validate_mp4(cyc_a):
                        cycles_video_map[(tid, pid, m)] = f"cycles_rollouts/{tid}_P_A_empty.mp4"
                if pid in ("P_A", "P_B") and rec.get("trajectory_path") and Path(rec["trajectory_path"]).is_file():
                    mp4_name = f"{tid}_{pid}_{m}.mp4"
                    mp4_path = VIDEOS_DIR / mp4_name
                    if not skip_mujoco_render:
                        render_jobs.append((tid, int(rec["layout"]), rec["trajectory_path"], str(mp4_path), mp4_name, False))
                    if _validate_mp4(mp4_path) or not skip_mujoco_render:
                        mujoco_video_map[(tid, pid, m)] = f"videos/{mp4_name}"

    if (not skip_mujoco_render) and render_jobs:
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_render_one_mp4, render_jobs))
        else:
            [_render_one_mp4(j) for j in render_jobs]

    n_cycles_rollouts = sum(1 for (t, p, m) in cycles_video_map if p in ("P_A", "P_B"))
    print(
        f"Verified {n_cycles_rollouts}/80 Cycles PBR Astra rollout MP4s + {len(mujoco_video_map)} MuJoCo dual-cam MP4s + {n_teach_vids}/36 teaching replay MP4s.",
        flush=True,
    )

    # --- Build complete structured REPORT_DATA JSON (zero duplicate prompt/HTML bloat!) ---
    tasks_data: list[dict[str, Any]] = []
    trials_data: dict[str, dict[str, Any]] = {}
    for tid in V4_TASKS:
        meta = EPISODE_META[tid]
        cyc_hero, ag_img, me_img = env_imgs[tid]
        op = opening_meta.get(tid, {})
        tasks_data.append(
            {
                "id": tid,
                "num": meta["num"],
                "title": meta["title"],
                "short": meta["short"],
                "command": meta["command"],
                "physics_badge": meta["physics_badge"],
                "hero": cyc_hero,
                "agent": ag_img,
                "metric": me_img,
                "featured_cycles": cycles_featured.get(tid, ""),
                "scene_objects_json": json.dumps(op.get("scene_objects", {}), indent=2),
                "branches": BRANCH_SPECS[tid],
            }
        )
        for pid in ("P_A", "P_B", "P_M1", "P_M2"):
            t_args = _task_args(tid, pid)
            for m in METHOD_ORDER:
                rec = by_key.get((tid, pid, m))
                if not rec:
                    continue
                sc = rec["score"]
                eval_dir = Path(rec["eval_dir"])
                trace_txt = (eval_dir / "reasoning_trace.txt").read_text(encoding="utf-8").strip() if (eval_dir / "reasoning_trace.txt").is_file() else ""
                code_txt = (eval_dir / "generated.py").read_text(encoding="utf-8").strip() if (eval_dir / "generated.py").is_file() else ""
                acct_txt = (eval_dir / "account.txt").read_text(encoding="utf-8").strip() if (eval_dir / "account.txt").is_file() else ""
                tok_in = int(rec.get("usage", {}).get("input_tokens", 0)) if isinstance(rec.get("usage"), dict) else 0
                err_txt = sc.get("execution_error") or rec.get("error") or ""
                tel = sc.get("telemetry", {}) if isinstance(sc.get("telemetry"), dict) else {}
                meta_bits: list[str] = [f"{tok_in:,} tok"]
                if "p95_speed_mps" in sc:
                    meta_bits.append(f"p95={sc['p95_speed_mps']} m/s")
                elif "p95_speed_mps" in tel:
                    meta_bits.append(f"p95={tel['p95_speed_mps']} m/s")
                if "landing_speed_mps" in sc:
                    meta_bits.append(f"land={sc['landing_speed_mps']} m/s")
                if "n_pauses" in sc:
                    meta_bits.append(f"pauses={sc['n_pauses']}")
                for pk, plbl in (
                    ("n_grounds", "grounds"),
                    ("n_water", "water"),
                    ("n_coffee_in_mug", "coffee"),
                    ("n_creamer_in_mug", "creamer"),
                    ("n_chili_in_pot", "chili_pot"),
                    ("n_chili_in_ram", "chili_ram"),
                    ("n_soy_in_ram", "soy_ram"),
                ):
                    if pk in sc:
                        meta_bits.append(f"{plbl}={sc[pk]}")

                b_results: dict[str, dict[str, Any]] = {}
                for bi, bspec in enumerate(BRANCH_SPECS[tid]):
                    bk = bspec["key"]
                    exp = t_args[bi]
                    ok_val = bool(sc.get(f"{bk}_match", False))
                    b_results[bk] = {
                        "ok": ok_val,
                        "expected": exp,
                        "expected_text": bspec["opt_a"] if exp == "a" else bspec["opt_b"],
                        "opposite_text": bspec["opt_b"] if exp == "a" else bspec["opt_a"],
                        "expected_detail": bspec["detail_a"] if exp == "a" else bspec["detail_b"],
                        "opposite_detail": bspec["detail_b"] if exp == "a" else bspec["detail_a"],
                        "observed": _branch_observed(tid, bk, sc, ok_val, exp),
                    }
                trials_data[f"{tid}|{pid}|{m}"] = {
                    "task_id": tid,
                    "persona": pid,
                    "method": m,
                    "tc": bool(sc.get("task_complete", False)),
                    "jm": bool(sc.get("joint_match", False)),
                    "pm": int(sc.get("n_prefs_matched", 0)),
                    "pt": int(sc.get("n_prefs_total", 4)),
                    "tokens": tok_in,
                    "error": str(err_txt),
                    "meta_line": " · ".join(meta_bits),
                    "branches": b_results,
                    "cycles_mp4": cycles_video_map.get((tid, pid, m), ""),
                    "mujoco_mp4": mujoco_video_map.get((tid, pid, m), ""),
                    "strip": strip_map.get((tid, pid, m), ""),
                    "account": acct_txt,
                    "trace": trace_txt,
                    "code": code_txt,
                }

    report_payload = {
        "tasks": tasks_data,
        "methods": list(METHOD_ORDER),
        "method_labels": METHOD_LABEL,
        "method_short": METHOD_SHORT,
        "method_colors": METHOD_COLOR,
        "personas": {pid: list(vec) for pid, vec in V4_PERSONAS.items()},
        "persona_guide": PERSONA_GUIDE,
        "visits": teach_map,
        "writers": writers_map,
        "trials": trials_data,
        "prompts": {
            "controller": BLIND_CONTROLLER_PROMPT,
            "ordinary_writer": BLIND_ORDINARY_WRITER_PROMPT,
            "structured_writer": BLIND_STRUCTURED_WRITER_PROMPT,
        },
    }
    payload_json = json.dumps(report_payload, ensure_ascii=False).replace("</", "<\\/")

    # --- KPI & Headline Table ---
    st = method_stats.get("structured", {})
    rp = method_stats.get("replay", {})
    od = method_stats.get("ordinary", {})
    em = method_stats.get("empty", {})
    tok_ratio = (rp.get("mean_tokens", 0) / max(1, st.get("mean_tokens", 1))) if st.get("mean_tokens") and rp.get("mean_tokens") else 0.0

    table_rows: list[str] = []
    for tid in V4_TASKS:
        meta = EPISODE_META[tid]
        cells = [
            f'<tr class="hl-row" onclick="selectTaskFromTable(\'{tid}\')">'
            f'<td><div class="ep-row-head">'
            f'<span class="ep-link-btn"><span class="ep-num">#{meta["num"]}</span> <strong>{html.escape(meta["title"])}</strong></span>'
            f'<button class="play-chip cyc-chip" type="button" onclick="event.stopPropagation(); jumpCompare(\'{tid}\', \'P_A\')" '
            f'title="Compare all 4 algorithms side-by-side in Cycles PBR">▶ Compare 4</button>'
            f'</div><div class="ep-sub">{html.escape(meta["physics_badge"])}</div></td>'
        ]
        for m in METHOD_ORDER:
            recs = by_mt.get((m, tid), [])
            if not recs:
                cells.append('<td class="num">—</td>')
                continue
            n = len(recs)
            tcr = sum(1 for r in recs if r["score"].get("task_complete"))
            pm = sum(int(r["score"].get("n_prefs_matched", 0)) for r in recs)
            pt = sum(int(r["score"].get("n_prefs_total", 4)) for r in recs)
            jm = sum(1 for r in recs if r["score"].get("joint_match"))
            ph, ptt = pcpa_by_mt.get((m, tid), (0, 8))
            pcpa_p = 100.0 * ph / max(1, ptt)
            pct = 100.0 * pm / max(1, pt)
            cls = "hi" if pcpa_p >= 25 else ("mid" if pcpa_p > 0 else "lo")
            cells.append(
                f'<td class="num hl-cell" onclick="event.stopPropagation(); inspectTrial(\'{tid}\', \'P_A\', \'{m}\', true)" '
                f'title="Click to expand {meta["short"]} × {METHOD_SHORT[m]} (Cycles video, context &amp; trace)">'
                f'<span class="pill {cls}">PCPA {ph}/{ptt} ({pcpa_p:.0f}%)</span>'
                f'<div class="cell-sub">TCR {tcr}/{n} · Indiv {pm}/{pt} ({pct:.0f}%) · 4/4: {jm}/{n}</div></td>'
            )
        table_rows.append("".join(cells) + "</tr>")

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Living With You (Benchmark v4) — Cycles PBR Multi-Granularity Explorer</title>
<style>
  :root {{
    --bg: #0b1120; --surface: #111827; --card: #162033; --border: #24324a;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #10b981; --blue: #3b82f6; --amber: #f59e0b; --red: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  .wrap {{ max-width: 1460px; margin: 0 auto; padding: 28px 22px 96px; }}
  .hero {{ background: linear-gradient(135deg, #0f172a 0%, #13253a 55%, #0d2b2a 100%); border: 1px solid var(--border); border-radius: 20px; padding: 30px 36px; margin-bottom: 24px; }}
  .hero-kicker {{ font-size: 11.5px; letter-spacing: 0.14em; text-transform: uppercase; color: var(--accent); font-weight: 700; }}
  h1 {{ margin: 8px 0 10px; font-size: 32px; line-height: 1.15; letter-spacing: -0.02em; }}
  .hero-sub {{ color: #cbd5e1; max-width: 980px; font-size: 15px; margin: 0 0 18px; }}
  .trust-strip {{ display: flex; flex-wrap: wrap; gap: 9px; }}
  .trust-pill {{ background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.35); color: #a7f3d0; padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 24px; }}
  .kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: 15px; padding: 18px 20px; }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); font-weight: 700; }}
  .kpi-val {{ font-size: 29px; font-weight: 800; margin: 5px 0 3px; letter-spacing: -0.02em; }}
  .kpi-val.emerald {{ color: #34d399; }} .kpi-val.blue {{ color: #60a5fa; }} .kpi-val.amber {{ color: #fbbf24; }}
  .kpi-note {{ font-size: 12px; color: var(--muted); }}
  .panel {{ background: var(--surface); border: 1px solid var(--border); border-radius: 18px; padding: 22px 26px; margin-bottom: 24px; }}
  h2 {{ margin: 0 0 8px; font-size: 21px; letter-spacing: -0.01em; }}
  h3 {{ margin: 0 0 8px; font-size: 17px; }}
  .muted {{ color: var(--muted); }}
  .chart-svg {{ width: 100%; max-width: 820px; height: auto; display: block; margin: 8px auto 12px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }}
  th, td {{ padding: 11px 9px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: middle; }}
  th {{ color: var(--muted); font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.06em; }}
  th.num, td.num {{ text-align: center; }}
  .ep-row-head {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }}
  .hl-row {{ cursor: pointer; transition: background 0.12s ease; }}
  .hl-row:hover {{ background: rgba(59,130,246,0.07); }}
  .hl-cell {{ cursor: pointer; border-radius: 8px; transition: background 0.12s ease; }}
  .hl-cell:hover {{ background: rgba(16,185,129,0.12); }}
  .detail-bar {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; background: #0f172a; border: 1px solid var(--border); border-radius: 14px; padding: 10px 16px; margin-bottom: 18px; position: sticky; top: 8px; z-index: 30; backdrop-filter: blur(8px); }}
  .detail-bar-grp {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
  .drawer {{ margin-top: 10px; background: #0f172a; border: 1px solid var(--border); border-radius: 11px; padding: 10px 13px; }}
  .drawer > summary {{ cursor: pointer; font-size: 13px; color: #e2e8f0; font-weight: 700; display: flex; align-items: center; justify-content: space-between; list-style: none; }}
  .drawer > summary::-webkit-details-marker {{ display: none; }}
  .drawer > summary::after {{ content: "Expand +"; font-size: 11px; color: #60a5fa; font-weight: 700; }}
  .drawer[open] > summary::after {{ content: "Collapse −"; color: #94a3b8; }}
  .drawer-body {{ margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border); }}
  .persona-strip {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-top: 10px; }}
  .persona-card {{ background: #111827; border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; font-size: 12px; }}
  .persona-card strong {{ color: #6ee7b7; display: block; margin-bottom: 3px; }}
  .wanted-banner {{ background: linear-gradient(135deg, rgba(16,185,129,0.10), rgba(59,130,246,0.10)); border: 1px solid rgba(59,130,246,0.35); border-radius: 12px; padding: 11px 14px; margin-bottom: 12px; font-size: 12.5px; }}
  .wanted-banner h4 {{ margin: 0 0 6px; font-size: 12.5px; text-transform: uppercase; letter-spacing: 0.06em; color: #93c5fd; }}
  .wanted-list {{ margin: 0; padding-left: 18px; display: grid; grid-template-columns: 1fr 1fr; gap: 4px 14px; }}
  .b-card-opp {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .b-card-obs {{ font-size: 11.5px; color: #fde68a; margin-top: 4px; }}
  .contrast-card {{ background: #0f172a; border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; margin-bottom: 10px; }}
  .contrast-card.ok {{ border-left: 4px solid #10b981; }}
  .contrast-card.no {{ border-left: 4px solid #ef4444; }}
  .contrast-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; }}
  .contrast-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .contrast-box {{ background: #162033; border: 1px solid var(--border); border-radius: 9px; padding: 9px 11px; font-size: 12.5px; line-height: 1.5; }}
  .contrast-box.want {{ border-color: rgba(16,185,129,0.35); }}
  .contrast-box.actual-ok {{ border-color: rgba(16,185,129,0.45); }}
  .contrast-box.actual-no {{ border-color: rgba(239,68,68,0.45); }}
  .contrast-lbl {{ font-size: 10.5px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 4px; }}
  .contrast-opp {{ font-size: 11.5px; color: var(--muted); margin-top: 7px; padding-top: 6px; border-top: 1px dashed #24324a; }}
  @media (max-width: 1040px) {{ .persona-strip, .wanted-list, .contrast-grid {{ grid-template-columns: 1fr; }} }}
  .ep-link-btn {{ background: none; border: none; padding: 0; color: var(--text); font: inherit; cursor: pointer; text-align: left; }}
  .ep-link-btn:hover {{ color: var(--accent); }}
  .ep-num {{ color: var(--accent); font-weight: 800; margin-right: 4px; }}
  .ep-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .pill {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-weight: 700; font-size: 11.5px; }}
  .pill.hi {{ background: rgba(16,185,129,0.18); color: #6ee7b7; }}
  .pill.mid {{ background: rgba(245,158,11,0.18); color: #fcd34d; }}
  .pill.lo {{ background: rgba(148,163,184,0.16); color: #cbd5e1; }}
  .cell-sub {{ font-size: 11px; color: var(--muted); margin-top: 3px; }}
  .cell-play {{ display: flex; justify-content: center; gap: 5px; margin-top: 6px; flex-wrap: wrap; }}
  .play-chip {{ background: rgba(59,130,246,0.16); border: 1px solid rgba(59,130,246,0.42); color: #bfdbfe; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 700; cursor: pointer; transition: all 0.14s ease; }}
  .play-chip:hover {{ background: rgba(59,130,246,0.34); color: #fff; transform: translateY(-1px); }}
  .play-chip.ok-chip {{ background: rgba(16,185,129,0.18); border-color: rgba(16,185,129,0.48); color: #6ee7b7; }}
  .play-chip.bad-chip {{ background: rgba(239,68,68,0.16); border-color: rgba(239,68,68,0.42); color: #fca5a5; }}
  .play-chip.cyc-chip {{ background: rgba(16,185,129,0.15); border-color: rgba(16,185,129,0.45); color: #a7f3d0; }}

  /* Multi-Granularity Filter Workbench */
  .slicer-box {{ background: #0f172a; border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px; display: flex; flex-direction: column; gap: 11px; margin-bottom: 16px; }}
  .slicer-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }}
  .slicer-lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); font-weight: 800; min-width: 96px; }}
  .f-btn {{ background: var(--card); color: #cbd5e1; border: 1px solid var(--border); border-radius: 8px; padding: 5px 10px; font-size: 12px; font-weight: 700; cursor: pointer; transition: all 0.12s ease; }}
  .f-btn:hover {{ border-color: #60a5fa; color: #fff; }}
  .f-btn.active {{ background: rgba(16,185,129,0.22); border-color: var(--accent); color: #6ee7b7; }}
  .f-btn.alg-empty.active {{ background: rgba(148,163,184,0.22); border-color: #94a3b8; color: #f1f5f9; }}
  .f-btn.alg-ordinary.active {{ background: rgba(245,158,11,0.22); border-color: #f59e0b; color: #fde68a; }}
  .f-btn.alg-structured.active {{ background: rgba(16,185,129,0.22); border-color: #10b981; color: #6ee7b7; }}
  .f-btn.alg-replay.active {{ background: rgba(59,130,246,0.24); border-color: #3b82f6; color: #bfdbfe; }}
  .slice-kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px; }}
  .skpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; }}
  .skpi-lbl {{ font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); font-weight: 700; }}
  .skpi-val {{ font-size: 20px; font-weight: 800; margin-top: 3px; }}
  .skpi-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .matrix-wrap {{ max-height: 440px; overflow-y: auto; border: 1px solid var(--border); border-radius: 12px; }}
  .matrix-wrap table {{ margin-top: 0; }}
  .matrix-wrap thead th {{ position: sticky; top: 0; background: #0f172a; z-index: 5; }}
  .b-def {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .p-chip {{ border: 1px solid var(--border); border-radius: 6px; padding: 2px 6px; font-size: 11px; font-weight: 700; cursor: pointer; margin: 1px 2px; display: inline-flex; align-items: center; gap: 3px; }}
  .p-chip.ok {{ background: rgba(16,185,129,0.18); border-color: rgba(16,185,129,0.45); color: #6ee7b7; }}
  .p-chip.no {{ background: rgba(239,68,68,0.16); border-color: rgba(239,68,68,0.4); color: #fca5a5; }}
  .p-chip:hover {{ filter: brightness(1.25); transform: translateY(-1px); }}
  .p-chip.sel-cell {{ outline: 2px solid #fff; outline-offset: 1px; }}

  /* Deep-Dive 2-Column Trial Inspector */
  .insp-bar {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; background: #0f172a; border: 1px solid var(--border); border-radius: 14px; padding: 12px 16px; margin-bottom: 16px; }}
  .insp-selectors {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  .sel-box {{ background: var(--card); color: #f1f5f9; border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; font-size: 12.5px; font-weight: 700; }}
  .insp-grid {{ display: grid; grid-template-columns: 1.08fr 1fr; gap: 18px; align-items: start; }}
  .vid-pane {{ background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 16px; position: sticky; top: 14px; }}
  .ctx-pane {{ background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 16px; }}
  .vid-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }}
  .vid-title {{ font-weight: 800; font-size: 14.5px; display: flex; align-items: center; gap: 8px; }}
  .m-dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
  .badge {{ padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 800; white-space: nowrap; }}
  .badge.ok {{ background: rgba(16,185,129,0.2); color: #6ee7b7; }}
  .badge.warn {{ background: rgba(245,158,11,0.2); color: #fcd34d; }}
  .badge.bad {{ background: rgba(239,68,68,0.2); color: #fca5a5; }}
  video {{ width: 100%; border-radius: 12px; background: #000; display: block; }}
  .strip-img {{ width: 100%; border-radius: 10px; border: 1px solid var(--border); display: block; }}
  .vid-toolbar {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin: 10px 0 12px; }}
  .branch-cards {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; }}
  .b-card {{ background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 9px 11px; }}
  .b-card.ok {{ border-color: rgba(16,185,129,0.45); }}
  .b-card.no {{ border-color: rgba(239,68,68,0.42); }}
  .b-card-top {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; font-size: 12px; font-weight: 700; }}
  .b-card-exp {{ font-size: 11.5px; color: #cbd5e1; margin-top: 4px; }}
  .b-card-src {{ margin-top: 5px; }}
  .tab-bar {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }}
  .tab-btn {{ background: #0f172a; color: #cbd5e1; border: 1px solid var(--border); border-radius: 9px; padding: 7px 13px; font-size: 12.5px; font-weight: 700; cursor: pointer; }}
  .tab-btn.active {{ background: rgba(59,130,246,0.22); border-color: var(--blue); color: #dbeafe; }}
  .sub-h {{ margin: 12px 0 5px; font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.07em; font-weight: 800; }}
  .in-imgs {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }}
  .in-imgs figure {{ margin: 0; background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 5px; }}
  .in-imgs img {{ width: 100%; border-radius: 5px; display: block; }}
  .in-imgs figcaption {{ font-size: 10.5px; color: var(--muted); text-align: center; margin-top: 4px; font-weight: 600; }}
  .cmd-box, .acct-box, .mem-empty {{ background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; font-size: 12.5px; color: #e2e8f0; }}
  .err-box {{ margin-top: 8px; background: rgba(239,68,68,0.16); border: 1px solid rgba(239,68,68,0.42); color: #fca5a5; padding: 7px 10px; border-radius: 8px; font-size: 12px; }}
  pre {{ margin: 4px 0 0; white-space: pre-wrap; word-break: break-word; font-size: 11.5px; color: #cbd5e1; max-height: 360px; overflow-y: auto; background: #090e1a; padding: 10px 12px; border-radius: 10px; border: 1px solid #1e293b; }}
  .note-pre {{ color: #d1fae5; border-color: rgba(16,185,129,0.35); }}
  .code-pre {{ color: #bfdbfe; }}
  details {{ margin-top: 10px; background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 8px 12px; }}
  summary {{ cursor: pointer; font-size: 12px; color: #93c5fd; font-weight: 700; }}
  .visit-pills {{ display: flex; flex-wrap: wrap; gap: 4px; margin: 6px 0 10px; }}
  .v-pill {{ background: #0f172a; border: 1px solid var(--border); color: #93c5fd; padding: 3px 8px; border-radius: 6px; font-size: 11px; font-weight: 700; cursor: pointer; }}
  .v-pill.active {{ background: rgba(16,185,129,0.22); border-color: var(--accent); color: #6ee7b7; }}
  .kf-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 8px; }}
  .kf-row img {{ width: 100%; border-radius: 6px; border: 1px solid var(--border); }}
  .cmp-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; }}
  .cmp-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 14px; display: flex; flex-direction: column; gap: 8px; }}
  .b-row {{ display: flex; flex-wrap: wrap; gap: 5px; }}
  .b-pill {{ font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; }}
  .b-ok {{ background: rgba(16,185,129,0.18); color: #6ee7b7; }}
  .b-no {{ background: rgba(239,68,68,0.18); color: #fca5a5; }}
  @media (max-width: 1040px) {{ .kpi-grid, .slice-kpis, .insp-grid, .cmp-grid, .branch-cards {{ grid-template-columns: 1fr; }} .vid-pane {{ position: static; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <div class="hero-kicker">BENCHMARK v4 ("LIVING WITH YOU") · BLENDER 4.3 CYCLES PBR · MULTI-GRANULARITY RESEARCH EXPLORER</div>
    <h1>10 Household Tasks. 4 Branching Points. 4 Algorithms.<br/>Photorealistic Cycles Rollouts + Full Context &amp; Trace Explorer.</h1>
    <p class="hero-sub">
      Zero-shot <code>gpt-6.2-astra</code> evaluation across <strong>No Note</strong>, <strong>Ordinary Note</strong>, <strong>Structured Note</strong>,
      and <strong>Direct Replay</strong> (160 trials = 10 tasks × 4 personas × 4 algorithms). Slice performance at any level of granularity—task, branching point,
      algorithm, or persona—and inspect the photorealistic <strong>Blender 4.3 Cycles PBR</strong> video, exact model inputs (including how notes were written from
      18 silent teaching replays), and Astra's reasoning trace &amp; zero-shot Python policy.
    </p>
    <div class="trust-strip">
      <span class="trust-pill">✓ 80/80 Oracle Gate Passed</span>
      <span class="trust-pill">✓ {n_cycles_rollouts}/80 Blender 4.3 Cycles PBR Astra Videos</span>
      <span class="trust-pill">✓ {n_teach_vids}/36 Saved Teaching Replay Clips</span>
      <span class="trust-pill">✓ 160/160 Zero-Leakage Trials &amp; Full Traces</span>
    </div>
  </header>

  <section class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Dual-Persona PCPA (0% Guess Floor)</div>
      <div class="kpi-val emerald">{rp.get('pcpa_pct', 0):.1f}%</div>
      <div class="kpi-note">Replay {rp.get('pcpa_hits', 0)}/{rp.get('pcpa_tot', 80)} · Structured {st.get('pcpa_pct', 0):.1f}% · Ordinary {od.get('pcpa_pct', 0):.1f}% · <strong>No Note {em.get('pcpa_pct', 0):.1f}%</strong></div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Individual Pref Transfer (50% Chance)</div>
      <div class="kpi-val emerald">{rp.get('pref_pct', 0):.1f}%</div>
      <div class="kpi-note">Replay {rp.get('pm', 0)}/{rp.get('pt', 0)} · Structured {st.get('pref_pct', 0):.1f}% · Ordinary {od.get('pref_pct', 0):.1f}% · No Note {em.get('pref_pct', 0):.1f}%</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Task Completion Rate</div>
      <div class="kpi-val blue">{rp.get('tcr_pct', 0):.1f}%</div>
      <div class="kpi-note">Replay {rp.get('tcr', 0)}/{rp.get('trials', 0)} · Structured {st.get('tcr', 0)}/{st.get('trials', 0)} · Ordinary {od.get('tcr', 0)}/{od.get('trials', 0)} · No Note {em.get('tcr', 0)}/{em.get('trials', 0)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Context Efficiency (Structured vs Replay)</div>
      <div class="kpi-val amber">{tok_ratio:.2f}×</div>
      <div class="kpi-note">Structured {st.get('mean_tokens', 0):,} tok vs Direct Replay {rp.get('mean_tokens', 0):,} tok per episode</div>
    </div>
  </section>

  <div class="detail-bar">
    <div class="detail-bar-grp">
      <span class="slicer-lbl" style="min-width:auto;">Detail View:</span>
      <button class="f-btn active" id="view-focus-btn" type="button" onclick="setDetailView('focus')">Focused Drill-Down (Recommended)</button>
      <button class="f-btn" id="view-compare-btn" type="button" onclick="setDetailView('compare')">⊞ Side-by-Side 4 Algorithms</button>
      <button class="f-btn" id="view-matrix-btn" type="button" onclick="setDetailView('matrix')">All 10 Tasks × 40 Branches Matrix</button>
    </div>
    <div class="detail-bar-grp">
      <span class="muted" style="font-size:12px;" id="active-combo-crumb"></span>
    </div>
  </div>

  <!-- SECTION 1: HEADLINE TABLE -->
  <section class="panel" id="headline-table">
    <h2>1. Headline Summary — 10 Tasks × 4 Algorithms</h2>
    <p class="muted" style="margin-top:0; font-size:13px;">
      Start here at a glance. Click any <strong>task row</strong> to drill into its 4 branching points, click any <strong>algorithm cell</strong> to expand that exact run combination (Cycles video + context + reasoning trace), or click <strong>▶ Compare 4</strong> to watch all 4 algorithms side-by-side.
    </p>
    {_build_svg_chart(method_stats)}
    <table>
      <thead>
        <tr>
          <th>Household Episode &amp; Physical Setup</th>
          <th class="num">No Note</th>
          <th class="num">Ordinary Note</th>
          <th class="num">Structured Note</th>
          <th class="num">Direct Replay</th>
        </tr>
      </thead>
      <tbody>
        {''.join(table_rows)}
      </tbody>
    </table>
  </section>

  <!-- SECTION 2: MULTI-GRANULARITY PERFORMANCE WORKBENCH -->
  <section class="panel" id="granularity-workbench">
    <h2>2. Multi-Granularity Explorer — Isolate Tasks, Branching Points, Algorithms &amp; Personas</h2>
    <p class="muted" style="margin-top:0; font-size:13px;">
      Slice the benchmark at any resolution. KPIs and the branch-level matrix update live; click any colored persona pill (<code>P_A</code>, <code>P_B</code>, <code>M1</code>, <code>M2</code>) to load that exact trial in the Deep-Dive Inspector below.
    </p>
    <div class="slicer-box">
      <div class="slicer-row" id="task-slicers">
        <span class="slicer-lbl">Task (10)</span>
      </div>
      <div class="slicer-row" id="branch-slicers">
        <span class="slicer-lbl">Branch Point</span>
      </div>
      <div class="slicer-row" id="method-slicers">
        <span class="slicer-lbl">Algorithm (4)</span>
      </div>
      <div class="slicer-row" id="persona-slicers">
        <span class="slicer-lbl">Persona (4)</span>
      </div>
      <details class="drawer" style="margin-top:2px;">
        <summary>Who Are Personas P_A, P_B, P_M1 &amp; P_M2? (Quick Reference Guide)</summary>
        <div class="drawer-body">
          <div class="persona-strip" id="persona-guide-cards"></div>
        </div>
      </details>
    </div>
    <div id="focused-wanted-banner"></div>
    <div class="slice-kpis" id="slice-kpis"></div>
    <div class="matrix-wrap">
      <table>
        <thead id="matrix-head"></thead>
        <tbody id="matrix-body"></tbody>
      </table>
    </div>
  </section>

  <!-- SECTION 3: DEEP-DIVE TRIAL & SIDE-BY-SIDE CYCLES INSPECTOR -->
  <section class="panel" id="trial-inspector">
    <h2>3. Trial Deep-Dive — Cycles PBR Output Video, Model Context, Note-Writing Pipeline &amp; Reasoning Trace</h2>
    <div class="insp-bar">
      <div class="insp-selectors">
        <select id="insp-task" class="sel-box" onchange="onInspSelect()"></select>
        <select id="insp-persona" class="sel-box" onchange="onInspSelect()">
          <option value="P_A">Persona P_A (Cycles MP4)</option>
          <option value="P_B">Persona P_B (Cycles MP4)</option>
          <option value="P_M1">Persona P_M1 (Mixed · Storyboard)</option>
          <option value="P_M2">Persona P_M2 (Mixed · Storyboard)</option>
        </select>
        <div id="insp-method-pills" style="display:flex; gap:5px; flex-wrap:wrap;"></div>
      </div>
      <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
        <button id="mode-single-btn" class="f-btn active" type="button" onclick="setInspMode('single')">Single Algorithm Deep-Dive</button>
        <button id="mode-compare-btn" class="f-btn" type="button" onclick="setInspMode('compare')">⊞ Compare All 4 Side-by-Side (Cycles PBR)</button>
      </div>
    </div>
    <div id="insp-stage"></div>
  </section>
</div>

<script>
const DATA = {payload_json};

const STATE = {{
  filterTask: 'ep_morning_coffee',
  filterBranch: 'ALL',
  filterMethods: new Set(['empty', 'ordinary', 'structured', 'replay']),
  filterPersona: 'ALL',
  inspTask: 'ep_morning_coffee',
  inspPersona: 'P_A',
  inspMethod: 'replay',
  inspMode: 'single',       // 'single' | 'compare'
  inspTab: 'contrast',      // 'contrast' | 'summary' | 'context' | 'writer' | 'reasoning'
  videoEngine: 'cycles',    // 'cycles' | 'mujoco'
  videoSpeed: 0.5,
  activeVisit: 0,
}};

function applyPlaybackRates() {{
  document.querySelectorAll('#insp-stage video').forEach(v => {{
    v.defaultPlaybackRate = STATE.videoSpeed;
    v.playbackRate = STATE.videoSpeed;
    if (!v.dataset.rateBound) {{
      v.dataset.rateBound = '1';
      v.addEventListener('loadedmetadata', () => {{ v.playbackRate = STATE.videoSpeed; }});
      v.addEventListener('play', () => {{ v.playbackRate = STATE.videoSpeed; }});
    }}
  }});
}}

function stepVideo(deltaSec) {{
  const v = document.querySelector('#insp-stage video');
  if (!v) return;
  v.pause();
  const dur = isFinite(v.duration) ? v.duration : 10;
  v.currentTime = Math.max(0, Math.min(dur, (v.currentTime || 0) + deltaSec));
}}

function selectTaskFromTable(tid) {{
  STATE.filterTask = tid;
  STATE.filterBranch = 'ALL';
  STATE.inspTask = tid;
  renderAll();
  document.getElementById('granularity-workbench').scrollIntoView({{ behavior: 'smooth', block: 'start' }});
}}

function setDetailView(mode) {{
  document.getElementById('view-focus-btn')?.classList.toggle('active', mode === 'focus');
  document.getElementById('view-compare-btn')?.classList.toggle('active', mode === 'compare');
  document.getElementById('view-matrix-btn')?.classList.toggle('active', mode === 'matrix');
  if (mode === 'matrix') {{
    STATE.filterTask = 'ALL';
    STATE.filterBranch = 'ALL';
    STATE.inspMode = 'single';
    renderAll();
    document.getElementById('granularity-workbench').scrollIntoView({{ behavior: 'smooth', block: 'start' }});
  }} else if (mode === 'compare') {{
    if (STATE.filterTask === 'ALL') STATE.filterTask = STATE.inspTask;
    STATE.inspMode = 'compare';
    renderAll();
    document.getElementById('trial-inspector').scrollIntoView({{ behavior: 'smooth', block: 'start' }});
  }} else {{
    if (STATE.filterTask === 'ALL') STATE.filterTask = STATE.inspTask;
    STATE.inspMode = 'single';
    renderAll();
  }}
}}

function esc(s) {{
  return String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}}
function getTask(tid) {{ return DATA.tasks.find(t => t.id === tid) || DATA.tasks[0]; }}
function getTrial(tid, pid, m) {{ return DATA.trials[tid + '|' + pid + '|' + m]; }}

function isolateTask(tid) {{
  STATE.filterTask = tid;
  STATE.filterBranch = 'ALL';
  STATE.inspTask = tid;
  renderAll();
  document.getElementById('granularity-workbench').scrollIntoView({{ behavior: 'smooth', block: 'start' }});
}}

function jumpCompare(tid, pid) {{
  STATE.inspTask = tid;
  STATE.inspPersona = pid || 'P_A';
  STATE.inspMode = 'compare';
  STATE.filterTask = tid;
  STATE.filterBranch = 'ALL';
  renderAll();
  document.getElementById('trial-inspector').scrollIntoView({{ behavior: 'smooth', block: 'start' }});
}}

function inspectTrial(tid, pid, m, scroll) {{
  STATE.filterTask = tid;
  STATE.filterBranch = 'ALL';
  STATE.inspTask = tid;
  STATE.inspPersona = pid;
  STATE.inspMethod = m;
  STATE.inspMode = 'single';
  renderAll();
  if (scroll) {{
    document.getElementById('trial-inspector').scrollIntoView({{ behavior: 'smooth', block: 'start' }});
  }}
}}

function jumpToVisit(visitIdx, scroll) {{
  STATE.activeVisit = visitIdx;
  if (STATE.inspMethod === 'ordinary' || STATE.inspMethod === 'structured') {{
    STATE.inspTab = 'writer';
  }} else {{
    STATE.inspTab = 'context';
    if (STATE.inspMethod === 'empty') STATE.inspMethod = 'replay';
  }}
  STATE.inspMode = 'single';
  renderInspector();
  if (scroll) {{
    document.getElementById('trial-inspector').scrollIntoView({{ behavior: 'smooth', block: 'start' }});
  }}
}}

function renderSlicers() {{
  // 1. Task buttons
  const tRow = document.getElementById('task-slicers');
  tRow.innerHTML = '<span class="slicer-lbl">Task (10)</span>' +
    `<button class="f-btn ${{STATE.filterTask === 'ALL' ? 'active' : ''}}" type="button" onclick="STATE.filterTask='ALL'; STATE.filterBranch='ALL'; renderWorkbench();">All 10 Tasks</button>` +
    DATA.tasks.map(t =>
      `<button class="f-btn ${{STATE.filterTask === t.id ? 'active' : ''}}" type="button" onclick="STATE.filterTask='${{t.id}}'; STATE.filterBranch='ALL'; STATE.inspTask='${{t.id}}'; renderAll();">#${{t.num}} ${{esc(t.short)}}</button>`
    ).join('');

  // 2. Branch buttons (task-specific 4 branches when 1 task isolated; trait groups when ALL tasks)
  const bRow = document.getElementById('branch-slicers');
  if (STATE.filterTask !== 'ALL') {{
    const t = getTask(STATE.filterTask);
    bRow.innerHTML = '<span class="slicer-lbl">4 Branches</span>' +
      `<button class="f-btn ${{STATE.filterBranch === 'ALL' ? 'active' : ''}}" type="button" onclick="STATE.filterBranch='ALL'; renderWorkbench();">All 4 Branches</button>` +
      t.branches.map((b, i) =>
        `<button class="f-btn ${{STATE.filterBranch === b.key ? 'active' : ''}}" type="button" onclick="STATE.filterBranch='${{b.key}}'; renderWorkbench();">${{i+1}}. ${{esc(b.label)}}</button>`
      ).join('');
  }} else {{
    const uniqueKeys = [];
    const keyLabels = {{}};
    for (const t of DATA.tasks) {{
      for (const b of t.branches) {{
        if (!keyLabels[b.key]) {{
          keyLabels[b.key] = b.key;
          uniqueKeys.push(b.key);
        }}
      }}
    }}
    bRow.innerHTML = '<span class="slicer-lbl">Branch Type</span>' +
      `<button class="f-btn ${{STATE.filterBranch === 'ALL' ? 'active' : ''}}" type="button" onclick="STATE.filterBranch='ALL'; renderWorkbench();">All 40 Branches (10 × 4)</button>` +
      uniqueKeys.map(k =>
        `<button class="f-btn ${{STATE.filterBranch === k ? 'active' : ''}}" type="button" onclick="STATE.filterBranch='${{k}}'; renderWorkbench();">${{esc(k)}}</button>`
      ).join('');
  }}

  // 3. Algorithm multi-select toggles
  const mRow = document.getElementById('method-slicers');
  mRow.innerHTML = '<span class="slicer-lbl">Algorithm (4)</span>' +
    `<button class="f-btn ${{STATE.filterMethods.size === 4 ? 'active' : ''}}" type="button" onclick="STATE.filterMethods=new Set(DATA.methods); renderWorkbench();">All 4</button>` +
    DATA.methods.map(m => {{
      const act = STATE.filterMethods.has(m) ? 'active' : '';
      return `<button class="f-btn alg-${{m}} ${{act}}" type="button" onclick="toggleMethod('${{m}}')" ondblclick="STATE.filterMethods=new Set(['${{m}}']); renderWorkbench();">${{esc(DATA.method_short[m])}}</button>`;
    }}).join('') +
    `<span class="muted" style="font-size:11px; margin-left:6px;">(click to toggle any subset; double-click to isolate 1)</span>`;

  // 4. Persona buttons + Quick Guide Cards
  const pRow = document.getElementById('persona-slicers');
  const pOpts = [['ALL', 'All 4 Personas'], ['P_A', 'P_A (All-A)'], ['P_B', 'P_B (All-B)'], ['P_M1', 'P_M1 (Mixed 1)'], ['P_M2', 'P_M2 (Mixed 2)']];
  pRow.innerHTML = '<span class="slicer-lbl">Persona (4)</span>' +
    pOpts.map(([k, lbl]) =>
      `<button class="f-btn ${{STATE.filterPersona === k ? 'active' : ''}}" type="button" onclick="STATE.filterPersona='${{k}}'; if('${{k}}'!=='ALL') STATE.inspPersona='${{k}}'; renderAll();">${{lbl}}</button>`
    ).join('');

  const pgDiv = document.getElementById('persona-guide-cards');
  if (pgDiv && !pgDiv.innerHTML) {{
    pgDiv.innerHTML = ['P_A', 'P_B', 'P_M1', 'P_M2'].map(pid => {{
      const g = DATA.persona_guide[pid];
      return `<div class="persona-card"><strong>${{esc(g.name)}}</strong><span class="muted">${{esc(g.summary)}}</span></div>`;
    }}).join('');
  }}

  const wb = document.getElementById('focused-wanted-banner');
  if (wb) {{
    if (STATE.filterTask !== 'ALL') {{
      const ft = getTask(STATE.filterTask);
      const showPid = STATE.filterPersona !== 'ALL' ? STATE.filterPersona : STATE.inspPersona;
      const sampleTr = getTrial(ft.id, showPid, 'replay') || getTrial(ft.id, showPid, 'structured');
      const items = ft.branches.map((b, i) => {{
        const expTxt = sampleTr?.branches[b.key]?.expected_text || '';
        const vProf = DATA.personas[showPid][b.visit].toUpperCase();
        return `<li><strong>${{i+1}}. ${{esc(b.label)}}:</strong> ${{esc(expTxt)}} <span class="muted">(from v${{b.visit}}:${{vProf}})</span></li>`;
      }}).join('');
      const pg = DATA.persona_guide[showPid];
      wb.innerHTML = `
        <div class="wanted-banner">
          <h4>What ${{showPid}} Wanted on #${{ft.num}} ${{esc(ft.short)}} <span style="font-weight:500; text-transform:none; color:#cbd5e1;">— ${{esc(pg.name)}}</span></h4>
          <ul class="wanted-list">${{items}}</ul>
        </div>
      `;
    }} else {{
      wb.innerHTML = '';
    }}
  }}
}}

function toggleMethod(m) {{
  if (STATE.filterMethods.has(m) && STATE.filterMethods.size > 1) {{
    STATE.filterMethods.delete(m);
  }} else {{
    STATE.filterMethods.add(m);
  }}
  renderWorkbench();
}}

function renderMatrix() {{
  const tasks = STATE.filterTask === 'ALL' ? DATA.tasks : [getTask(STATE.filterTask)];
  const methods = DATA.methods.filter(m => STATE.filterMethods.has(m));
  const personas = STATE.filterPersona === 'ALL' ? ['P_A', 'P_B', 'P_M1', 'P_M2'] : [STATE.filterPersona];

  // Recompute live slice KPIs per selected algorithm!
  const kpiDiv = document.getElementById('slice-kpis');
  kpiDiv.innerHTML = methods.map(m => {{
    let bHits = 0, bTot = 0, pcpaHits = 0, pcpaTot = 0, tcHits = 0, tcTot = 0, tokSum = 0, tokN = 0;
    const seenTrial = new Set();
    for (const t of tasks) {{
      const branches = STATE.filterBranch === 'ALL' ? t.branches : t.branches.filter(b => b.key === STATE.filterBranch);
      if (!branches.length) continue;
      for (const pid of personas) {{
        const tr = getTrial(t.id, pid, m);
        if (!tr) continue;
        if (!seenTrial.has(t.id + '|' + pid)) {{
          seenTrial.add(t.id + '|' + pid);
          tcTot += 1;
          if (tr.tc) tcHits += 1;
          if (tr.tokens) {{ tokSum += tr.tokens; tokN += 1; }}
        }}
        for (const b of branches) {{
          bTot += 1;
          if (tr.branches[b.key]?.ok) bHits += 1;
        }}
      }}
      if (STATE.filterPersona === 'ALL') {{
        for (const [p1, p2] of [['P_A', 'P_B'], ['P_M1', 'P_M2']]) {{
          const tr1 = getTrial(t.id, p1, m), tr2 = getTrial(t.id, p2, m);
          if (!tr1 || !tr2) continue;
          for (const b of branches) {{
            pcpaTot += 1;
            if (tr1.branches[b.key]?.ok && tr2.branches[b.key]?.ok) pcpaHits += 1;
          }}
        }}
      }}
    }}
    const bPct = bTot ? (100 * bHits / bTot).toFixed(1) : '0.0';
    const tcPct = tcTot ? (100 * tcHits / tcTot).toFixed(1) : '0.0';
    const pcpaStr = pcpaTot ? ` · PCPA ${{pcpaHits}}/${{pcpaTot}} (${{(100*pcpaHits/pcpaTot).toFixed(1)}}%)` : '';
    const avgTok = tokN ? Math.round(tokSum / tokN).toLocaleString() : '—';
    return `
      <div class="skpi">
        <div class="skpi-lbl"><span class="m-dot" style="background:${{DATA.method_colors[m]}}; width:8px; height:8px; margin-right:5px;"></span>${{esc(DATA.method_short[m])}}</div>
        <div class="skpi-val" style="color:${{DATA.method_colors[m]}}">${{bPct}}% <span style="font-size:12px; color:#94a3b8; font-weight:600;">(${{bHits}}/${{bTot}} branch matches)</span></div>
        <div class="skpi-sub">TCR ${{tcHits}}/${{tcTot}} (${{tcPct}}%)${{pcpaStr}} · ${{avgTok}} tok</div>
      </div>
    `;
  }}).join('');

  // Render Task x Branch x Algorithm matrix
  document.getElementById('matrix-head').innerHTML =
    '<tr><th>Task &amp; Branching Point (A vs B · Source Visit)</th>' +
    methods.map(m => `<th class="num"><span class="m-dot" style="background:${{DATA.method_colors[m]}}; width:8px; height:8px; margin-right:5px;"></span>${{esc(DATA.method_short[m])}}</th>`).join('') +
    '</tr>';

  const rows = [];
  for (const t of tasks) {{
    const branches = STATE.filterBranch === 'ALL' ? t.branches : t.branches.filter(b => b.key === STATE.filterBranch);
    for (const b of branches) {{
      let rowHtml = `<td>
        <div><span class="ep-num">#${{t.num}}</span> <strong>${{esc(t.short)}}</strong> · <span style="color:#93c5fd; font-weight:700;">${{esc(b.label)}}</span>
          <button class="play-chip" style="margin-left:6px; padding:1px 7px;" type="button" onclick="jumpToVisit(${{b.visit}}, true)">Taught in v${{b.visit}}</button>
        </div>
        <div class="b-def"><strong>A:</strong> ${{esc(b.opt_a)}} &nbsp;|&nbsp; <strong>B:</strong> ${{esc(b.opt_b)}}</div>
      </td>`;
      for (const m of methods) {{
        const chips = personas.map(pid => {{
          const tr = getTrial(t.id, pid, m);
          if (!tr) return '';
          const ok = tr.branches[b.key]?.ok;
          const shortP = pid.replace('P_', '');
          const isSel = (STATE.inspTask === t.id && STATE.inspPersona === pid && STATE.inspMethod === m) ? 'sel-cell' : '';
          return `<button class="p-chip ${{ok ? 'ok' : 'no'}} ${{isSel}}" type="button" onclick="inspectTrial('${{t.id}}','${{pid}}','${{m}}',true)" title="${{t.title}} · ${{DATA.method_short[m]}} · ${{pid}} (${{ok ? 'Matched' : 'Missed'}})">${{shortP}} ${{ok ? '✓' : '✗'}}</button>`;
        }}).join('');
        let pcpaNote = '';
        if (STATE.filterPersona === 'ALL') {{
          let ph = 0;
          for (const [p1, p2] of [['P_A', 'P_B'], ['P_M1', 'P_M2']]) {{
            if (getTrial(t.id, p1, m)?.branches[b.key]?.ok && getTrial(t.id, p2, m)?.branches[b.key]?.ok) ph++;
          }}
          pcpaNote = `<div class="cell-sub">PCPA ${{ph}}/2</div>`;
        }}
        rowHtml += `<td class="num"><div>${{chips}}</div>${{pcpaNote}}</td>`;
      }}
      rows.push('<tr>' + rowHtml + '</tr>');
    }}
  }}
  document.getElementById('matrix-body').innerHTML = rows.join('') || '<tr><td colspan="5" class="num muted">No branches match current filter.</td></tr>';
}}

function renderWorkbench() {{
  renderSlicers();
  renderMatrix();
}}

function onInspSelect() {{
  STATE.inspTask = document.getElementById('insp-task').value;
  STATE.inspPersona = document.getElementById('insp-persona').value;
  renderInspector();
  renderMatrix();
}}

function setInspMode(mode) {{
  STATE.inspMode = mode;
  renderInspector();
}}

function setVideoEngine(eng) {{
  STATE.videoEngine = eng;
  renderInspector();
}}

function setVideoSpeed(spd) {{
  STATE.videoSpeed = spd;
  applyPlaybackRates();
  renderInspector();
}}

function playAllCompare() {{
  applyPlaybackRates();
  document.querySelectorAll('#insp-stage video').forEach(v => {{
    v.playbackRate = STATE.videoSpeed;
    v.currentTime = 0;
    v.play().catch(() => {{}});
  }});
}}

function renderVisitPlayerHtml(pid, activeV) {{
  const profVec = DATA.personas[pid];
  const vKey = 'v' + activeV + '_' + profVec[activeV];
  const vObj = DATA.visits[vKey];
  const pills = profVec.map((pr, idx) =>
    `<button class="v-pill ${{idx === activeV ? 'active' : ''}}" type="button" onclick="STATE.activeVisit=${{idx}}; renderInspector();">v${{idx}}:${{pr.toUpperCase()}}</button>`
  ).join('');
  if (!vObj) return `<div class="visit-pills">${{pills}}</div><div class="mem-empty">No teaching replay recorded for ${{vKey}}.</div>`;
  const thumbs = (vObj.frames || []).map(f => `<img src="${{f}}" loading="lazy" alt="keyframe"/>`).join('');
  const tel = vObj.telemetry || {{}};
  return `
    <div class="visit-pills">${{pills}}</div>
    <div style="background:#0f172a; border:1px solid var(--border); border-radius:12px; padding:12px;">
      <div class="vid-head" style="margin-bottom:6px;">
        <span class="vid-title" style="font-size:13px;">${{esc(vObj.title)}} · Profile ${{vObj.profile.toUpperCase()}}</span>
        <span class="badge warn">${{esc(vObj.reaction)}}</span>
      </div>
      <div class="muted" style="font-size:12px; margin-bottom:8px;">Command: “${{esc(vObj.command)}}”</div>
      <video controls preload="metadata" poster="${{vObj.poster}}" playsinline muted loop src="${{vObj.mp4}}" style="max-height:240px;"></video>
      <div class="kf-row">${{thumbs}}</div>
      <div class="cell-sub" style="margin-top:6px;">Telemetry: p95=${{tel.p95_speed_mps ?? '?'}} m/s · land=${{tel.landing_speed_mps ?? '?'}} m/s · pauses=${{tel.n_pauses ?? 0}}</div>
    </div>
  `;
}}

function renderInspector() {{
  const tSel = document.getElementById('insp-task');
  if (tSel && !tSel.options.length) {{
    tSel.innerHTML = DATA.tasks.map(t => `<option value="${{t.id}}">#${{t.num}} · ${{esc(t.title)}}</option>`).join('');
  }}
  if (tSel) tSel.value = STATE.inspTask;
  const pSel = document.getElementById('insp-persona');
  if (pSel) pSel.value = STATE.inspPersona;

  document.getElementById('mode-single-btn').classList.toggle('active', STATE.inspMode === 'single');
  document.getElementById('mode-compare-btn').classList.toggle('active', STATE.inspMode === 'compare');

  const mPills = document.getElementById('insp-method-pills');
  mPills.innerHTML = DATA.methods.map(m => {{
    const tr = getTrial(STATE.inspTask, STATE.inspPersona, m);
    const pmTxt = tr ? ` (${{tr.pm}}/${{tr.pt}})` : '';
    const act = (STATE.inspMode === 'single' && STATE.inspMethod === m) ? 'active' : '';
    return `<button class="f-btn alg-${{m}} ${{act}}" type="button" onclick="STATE.inspMethod='${{m}}'; STATE.inspMode='single'; renderInspector(); renderMatrix();">${{esc(DATA.method_short[m])}}${{pmTxt}}</button>`;
  }}).join('');

  const t = getTask(STATE.inspTask);
  const stage = document.getElementById('insp-stage');

  if (STATE.inspMode === 'compare') {{
    const cards = DATA.methods.map(m => {{
      const tr = getTrial(t.id, STATE.inspPersona, m);
      if (!tr) return '';
      const bcls = tr.jm ? 'ok' : (tr.tc ? 'warn' : 'bad');
      const btxt = tr.jm ? '4/4 JOINT' : ((tr.tc ? 'TC OK' : 'TC FAIL') + ' · ' + tr.pm + '/' + tr.pt);
      const vidSrc = (STATE.videoEngine === 'cycles' && tr.cycles_mp4) ? tr.cycles_mp4 : (tr.mujoco_mp4 || tr.cycles_mp4);
      const poster = (STATE.videoEngine === 'cycles' && tr.cycles_mp4) ? t.hero : t.agent;
      const media = vidSrc
        ? `<video controls preload="metadata" poster="${{poster}}" playsinline muted loop src="${{vidSrc}}"></video>`
        : `<img class="strip-img" src="${{tr.strip}}" alt="storyboard"/>`;
      const bpills = t.branches.map(b => {{
        const ok = tr.branches[b.key]?.ok;
        return `<span class="b-pill ${{ok ? 'b-ok' : 'b-no'}}">${{ok ? '✓' : '✗'}} ${{esc(b.label)}}</span>`;
      }}).join('');
      return `
        <div class="cmp-card">
          <div class="vid-head" style="margin-bottom:2px;">
            <span class="vid-title"><span class="m-dot" style="background:${{DATA.method_colors[m]}}"></span>${{esc(DATA.method_labels[m])}} · ${{STATE.inspPersona}}</span>
            <span class="badge ${{bcls}}">${{btxt}}</span>
          </div>
          ${{media}}
          <div class="b-row">${{bpills}}</div>
          <div class="cell-sub">${{esc(tr.meta_line)}}</div>
          <div style="display:flex; gap:6px; flex-wrap:wrap;">
            <button class="play-chip" type="button" onclick="STATE.inspMethod='${{m}}'; STATE.inspMode='single'; STATE.inspTab='context'; renderInspector();">Inspect Context</button>
            ${{(m === 'ordinary' || m === 'structured') ? `<button class="play-chip ok-chip" type="button" onclick="STATE.inspMethod='${{m}}'; STATE.inspMode='single'; STATE.inspTab='writer'; renderInspector();">How Note Was Written</button>` : ''}}
            <button class="play-chip" type="button" onclick="STATE.inspMethod='${{m}}'; STATE.inspMode='single'; STATE.inspTab='reasoning'; renderInspector();">Reasoning Trace &amp; Code</button>
          </div>
        </div>
      `;
    }}).join('');
    stage.innerHTML = `
      <div class="vid-toolbar" style="margin-top:0;">
        <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
          <button class="play-chip ok-chip" type="button" onclick="playAllCompare()">▶ Play All 4 Simultaneously</button>
          <button class="f-btn ${{STATE.videoEngine==='cycles'?'active':''}}" type="button" onclick="setVideoEngine('cycles')">✦ Blender 4.3 Cycles PBR</button>
          <button class="f-btn ${{STATE.videoEngine==='mujoco'?'active':''}}" type="button" onclick="setVideoEngine('mujoco')">MuJoCo Dual-Cam</button>
        </div>
        <div style="display:flex; gap:5px; align-items:center;">
          <span class="muted" style="font-size:12px;">Speed:</span>
          ${{[[0.25,'0.25× Slow'],[0.5,'0.5× Relaxed'],[1.0,'1× Fast'],[2.0,'2×']].map(([s,lbl]) => `<button class="f-btn ${{STATE.videoSpeed===s?'active':''}}" type="button" onclick="setVideoSpeed(${{s}})">${{lbl}}</button>`).join('')}}
        </div>
      </div>
      <div class="cmp-grid">${{cards}}</div>
    `;
    applyPlaybackRates();
    return;
  }}

  // Single-Algorithm 2-Column Deep-Dive View
  const tr = getTrial(t.id, STATE.inspPersona, STATE.inspMethod);
  if (!tr) {{
    stage.innerHTML = '<div class="mem-empty">No trial record found for this selection.</div>';
    return;
  }}
  const bcls = tr.jm ? 'ok' : (tr.tc ? 'warn' : 'bad');
  const btxt = tr.jm ? '4/4 JOINT MATCH' : ((tr.tc ? 'TASK COMPLETE' : 'TASK INCOMPLETE') + ' · ' + tr.pm + '/' + tr.pt + ' PREFS');
  const hasCycles = Boolean(tr.cycles_mp4);
  const hasMujoco = Boolean(tr.mujoco_mp4);
  const useCycles = (STATE.videoEngine === 'cycles' && hasCycles) || (!hasMujoco && hasCycles);
  const vidSrc = useCycles ? tr.cycles_mp4 : tr.mujoco_mp4;
  const vidPoster = useCycles ? t.hero : t.agent;

  const mediaHtml = vidSrc
    ? `<video controls preload="metadata" poster="${{vidPoster}}" playsinline muted loop src="${{vidSrc}}"></video>`
    : (tr.strip
        ? `<img class="strip-img" src="${{tr.strip}}" alt="rollout storyboard"/><div class="cell-sub" style="margin-top:6px;">Mixed-persona trials (${{STATE.inspPersona}}) show 6-frame storyboards; switch to <strong>P_A</strong> or <strong>P_B</strong> above for full Cycles PBR MP4 video.</div>`
        : '<div class="mem-empty">No media recorded.</div>');

  // Keep compact 4-card scorecard under the video clean & uncluttered (plain English 1-liner + match badge)
  const branchCardsHtml = t.branches.map((b, idx) => {{
    const res = tr.branches[b.key];
    const ok = Boolean(res?.ok);
    return `
      <div class="b-card ${{ok ? 'ok' : 'no'}}">
        <div class="b-card-top">
          <span>${{idx+1}}. ${{esc(b.label)}}</span>
          <span class="badge ${{ok ? 'ok' : 'bad'}}">${{ok ? '✓ MATCH' : '✗ MISS'}}</span>
        </div>
        <div class="b-card-exp"><strong style="color:#a7f3d0;">Wanted:</strong> ${{esc(res?.expected_text || '')}}</div>
        ${{res?.observed ? `<div class="b-card-obs"><strong>Actual:</strong> ${{esc(res.observed)}}</div>` : ''}}
      </div>
    `;
  }}).join('');

  // Right-pane tabs: Plain-English Wanted-vs-Actual Guide (default!) + Overview Drawers + Context + How Note Was Written + Reasoning & Code
  const isNoteMethod = (STATE.inspMethod === 'ordinary' || STATE.inspMethod === 'structured');
  if (!isNoteMethod && STATE.inspTab === 'writer') STATE.inspTab = 'contrast';

  const wObj = isNoteMethod ? (DATA.writers[STATE.inspPersona + '_' + STATE.inspMethod] || {{}}) : null;
  const personName = STATE.inspPersona === 'P_A' ? 'Person A' : (STATE.inspPersona === 'P_B' ? 'Person B' : (STATE.inspPersona === 'P_M1' ? 'Person M1' : 'Person M2'));
  const otherPerson = STATE.inspPersona === 'P_A' ? 'Person B' : (STATE.inspPersona === 'P_B' ? 'Person A' : (STATE.inspPersona === 'P_M1' ? 'Person M2' : 'Person M1'));
  let tabBody = '';
  if (STATE.inspTab === 'contrast') {{
    const contrastCards = t.branches.map((b, idx) => {{
      const res = tr.branches[b.key];
      const ok = Boolean(res?.ok);
      const vProf = DATA.personas[STATE.inspPersona][b.visit].toUpperCase();
      const vKey = 'v' + b.visit + '_' + DATA.personas[STATE.inspPersona][b.visit];
      const vObj = DATA.visits[vKey];
      const vReact = vObj?.reaction || '';
      return `
        <div class="contrast-card ${{ok ? 'ok' : 'no'}}">
          <div class="contrast-head">
            <strong style="font-size:13.5px;">${{idx+1}}. ${{esc(b.label)}}</strong>
            <span class="badge ${{ok ? 'ok' : 'bad'}}">${{ok ? '✓ ASTRA MATCHED' : '✗ ASTRA MISSED'}}</span>
          </div>
          <div class="contrast-grid">
            <div class="contrast-box want">
              <div class="contrast-lbl" style="color:#6ee7b7;">What ${{personName}} Wanted (What to Look For)</div>
              <div>${{esc(res?.expected_detail || res?.expected_text || '')}}</div>
              <div class="contrast-opp"><strong>Contrast (${{otherPerson}} wants the opposite):</strong> ${{esc(res?.opposite_text || '')}}</div>
            </div>
            <div class="contrast-box ${{ok ? 'actual-ok' : 'actual-no'}}">
              <div class="contrast-lbl" style="color:${{ok ? '#6ee7b7' : '#fca5a5'}};">What Astra Actually Did (${{esc(DATA.method_short[STATE.inspMethod])}})</div>
              <div>${{esc(res?.observed || (ok ? 'Astra followed this preference.' : 'Astra did not follow this preference.'))}}</div>
              <div class="contrast-opp">
                <strong>Earlier teaching example:</strong>
                <button class="play-chip" style="margin-top:4px;" type="button" onclick="jumpToVisit(${{b.visit}}, false)">▶ Watch v${{b.visit}} (${{vProf}})${{vReact ? ' · ' + esc(vReact.slice(0, 48)) : ''}}</button>
              </div>
            </div>
          </div>
        </div>
      `;
    }}).join('');
    tabBody = `
      <div class="cmd-box" style="margin-bottom:12px;">
        <strong>Task request given to Astra:</strong> “${{esc(t.command)}}”
        <div class="muted" style="margin-top:4px; font-size:12px;"><strong>${{esc(DATA.persona_guide[STATE.inspPersona].name)}}:</strong> ${{esc(DATA.persona_guide[STATE.inspPersona].summary)}}</div>
      </div>
      ${{contrastCards}}
      <details class="drawer">
        <summary>Astra's Own Short Summary of What It Did</summary>
        <div class="drawer-body"><div class="acct-box">${{esc(tr.account || '(none)')}}</div></div>
      </details>
    `;
  }} else if (STATE.inspTab === 'summary') {{
    const quickCtx = STATE.inspMethod === 'empty'
      ? `<div class="mem-empty">No prior memory — zero-shot blind control from current scene images &amp; <code>objects()</code> only.</div>`
      : (isNoteMethod
          ? `<details class="drawer"><summary>Personal Note Passed to Astra (${{wObj.words || 0}} words · click to expand)</summary><div class="drawer-body"><pre class="note-pre">${{esc(wObj.note || '(empty)')}}</pre><div style="margin-top:8px;"><button class="play-chip ok-chip" type="button" onclick="STATE.inspTab='writer'; renderInspector();">Inspect How This Note Was Written (18 Visits + Writer Trace) →</button></div></div></details>`
          : `<details class="drawer"><summary>18 Silent Teaching Replay Clips Passed Directly to Astra (click to expand)</summary><div class="drawer-body">${{renderVisitPlayerHtml(STATE.inspPersona, STATE.activeVisit)}}</div></details>`);
    tabBody = `
      <div class="sub-h" style="margin-top:0;">User Command</div>
      <div class="cmd-box">“${{esc(t.command)}}”</div>
      <div class="sub-h">Astra's Self-Account of This Run</div>
      <div class="acct-box">${{esc(tr.account || '(none)')}}</div>
      <div class="sub-h">Expand Only What You Want to Inspect</div>
      ${{quickCtx}}
      <details class="drawer">
        <summary>Opening Scene Views Sent to Astra (Cycles + Agent + 50 mm Metric)</summary>
        <div class="drawer-body">
          <div class="in-imgs">
            <figure><img src="${{t.hero}}" loading="lazy"/><figcaption>Blender Cycles PBR Scene</figcaption></figure>
            <figure><img src="${{t.agent}}" loading="lazy"/><figcaption>Agent View (Model Input)</figcaption></figure>
            <figure><img src="${{t.metric}}" loading="lazy"/><figcaption>50 mm Metric View (Model Input)</figcaption></figure>
          </div>
        </div>
      </details>
      <details class="drawer">
        <summary>Full Astra Reasoning Trace (${{(tr.trace || '').length.toLocaleString()}} chars)</summary>
        <div class="drawer-body"><pre>${{esc(tr.trace || '(empty)')}}</pre></div>
      </details>
      <details class="drawer">
        <summary>Zero-Shot Generated Python Code-as-Policy</summary>
        <div class="drawer-body"><pre class="code-pre">${{esc(tr.code || '(empty)')}}</pre></div>
      </details>
      <details class="drawer">
        <summary>Raw Neutral scene_objects JSON &amp; Zero-Leakage Controller Prompt</summary>
        <div class="drawer-body">
          <div class="sub-h" style="margin-top:0;">scene_objects JSON</div>
          <pre>${{esc(t.scene_objects_json)}}</pre>
          <div class="sub-h">Blind Controller System Prompt</div>
          <pre>${{esc(DATA.prompts.controller)}}</pre>
        </div>
      </details>
    `;
  }} else if (STATE.inspTab === 'context') {{
    let memBlock = '';
    if (STATE.inspMethod === 'empty') {{
      memBlock = `<div class="sub-h">Memory Input Passed to Astra</div><div class="mem-empty"><strong>None (Cold-Start Baseline).</strong> Astra receives ONLY the opening RGB images, neutral <code>objects()</code> JSON, user command, and zero-leakage blind controller prompt.</div>`;
    }} else if (isNoteMethod) {{
      memBlock = `
        <div class="sub-h" style="display:flex; justify-content:space-between; align-items:center;">
          <span>${{esc(DATA.method_short[STATE.inspMethod])}} Passed Into Astra Context (${{wObj.words || 0}} words)</span>
          <button class="play-chip ok-chip" type="button" onclick="STATE.inspTab='writer'; renderInspector();">See How This Note Was Written →</button>
        </div>
        <pre class="note-pre">${{esc(wObj.note || '(empty)')}}</pre>
      `;
    }} else {{
      memBlock = `
        <div class="sub-h">18 Interactive Teaching Replay Clips Passed Directly Into Astra (${{STATE.inspPersona}})</div>
        ${{renderVisitPlayerHtml(STATE.inspPersona, STATE.activeVisit)}}
      `;
    }}
    tabBody = `
      <div class="sub-h" style="margin-top:0;">User Command</div>
      <div class="cmd-box">“${{esc(t.command)}}”</div>
      <div class="sub-h">Opening Scene Views Given to Astra</div>
      <div class="in-imgs">
        <figure><img src="${{t.hero}}" loading="lazy"/><figcaption>Blender Cycles PBR Scene</figcaption></figure>
        <figure><img src="${{t.agent}}" loading="lazy"/><figcaption>Agent View (Model Input)</figcaption></figure>
        <figure><img src="${{t.metric}}" loading="lazy"/><figcaption>50 mm Metric View (Model Input)</figcaption></figure>
      </div>
      ${{memBlock}}
      <details class="drawer"><summary>Neutral scene_objects JSON Passed to Astra</summary><div class="drawer-body"><pre>${{esc(t.scene_objects_json)}}</pre></div></details>
      <details class="drawer"><summary>Zero-Leakage Blind Controller System Prompt</summary><div class="drawer-body"><pre>${{esc(DATA.prompts.controller)}}</pre></div></details>
    `;
  }} else if (STATE.inspTab === 'writer') {{
    const w = wObj || {{}};
    const wPrompt = STATE.inspMethod === 'structured' ? DATA.prompts.structured_writer : DATA.prompts.ordinary_writer;
    tabBody = `
      <div class="cmd-box" style="margin-bottom:10px;">
        <strong>Two-Stage Memory Pipeline (${{esc(DATA.method_short[STATE.inspMethod])}} · ${{STATE.inspPersona}}):</strong>
        The blind writer watches the 18 chronological silent teaching visits (zero mention of test tasks or preference categories),
        writes its reasoning trace &amp; hypotheses, and outputs the <strong>${{w.words || 0}}-word personal note</strong> (${{(w.input_tokens || 0).toLocaleString()}} writer input tokens) passed downstream to Astra.
      </div>
      <div class="sub-h">Resulting Personal Note Written for ${{STATE.inspPersona}}</div>
      <pre class="note-pre">${{esc(w.note || '(empty)')}}</pre>
      <details class="drawer"><summary>${{esc(w.extra_label || 'Writer Hypotheses')}} (${{(w.extra || '').length.toLocaleString()}} chars)</summary><div class="drawer-body"><pre>${{esc(w.extra || '(empty)')}}</pre></div></details>
      <details class="drawer"><summary>Full Writer Reasoning Trace (${{(w.trace || '').length.toLocaleString()}} chars)</summary><div class="drawer-body"><pre>${{esc(w.trace || '(empty)')}}</pre></div></details>
      <details class="drawer"><summary>Exact Blind Writer System Prompt (Zero Leakage)</summary><div class="drawer-body"><pre>${{esc(wPrompt)}}</pre></div></details>
      <details class="drawer"><summary>Exact 18 Teaching Replay Videos Fed to the Writer (${{STATE.inspPersona}})</summary><div class="drawer-body">${{renderVisitPlayerHtml(STATE.inspPersona, STATE.activeVisit)}}</div></details>
    `;
  }} else {{
    tabBody = `
      <div class="sub-h" style="margin-top:0;">Astra Self-Account</div>
      <div class="acct-box">${{esc(tr.account || '(none)')}}</div>
      <div class="sub-h">Full Astra Reasoning Trace (${{(tr.trace || '').length.toLocaleString()}} chars)</div>
      <pre>${{esc(tr.trace || '(empty)')}}</pre>
      <div class="sub-h">Zero-Shot Generated Python Code-as-Policy</div>
      <pre class="code-pre">${{esc(tr.code || '(empty)')}}</pre>
    `;
  }}

  const crumb = document.getElementById('active-combo-crumb');
  if (crumb) {{
    crumb.innerHTML = `Active run: <strong>#${{t.num}} ${{esc(t.short)}}</strong> · <strong>${{STATE.inspPersona}}</strong> · <strong style="color:${{DATA.method_colors[STATE.inspMethod]}}">${{esc(DATA.method_short[STATE.inspMethod])}}</strong>`;
  }}

  const flipP = STATE.inspPersona === 'P_A' ? 'P_B' : 'P_A';
  stage.innerHTML = `
    <div class="insp-grid">
      <div class="vid-pane">
        <div class="vid-head">
          <span class="vid-title"><span class="m-dot" style="background:${{DATA.method_colors[STATE.inspMethod]}}"></span>#${{t.num}} ${{esc(t.title)}} · ${{esc(DATA.method_short[STATE.inspMethod])}} · ${{STATE.inspPersona}}</span>
          <span class="badge ${{bcls}}">${{btxt}}</span>
        </div>
        ${{mediaHtml}}
        <div class="vid-toolbar">
          <div style="display:flex; gap:5px; flex-wrap:wrap;">
            ${{hasCycles ? `<button class="f-btn ${{useCycles?'active':''}}" type="button" onclick="setVideoEngine('cycles')">✦ Cycles PBR</button>` : ''}}
            ${{hasMujoco ? `<button class="f-btn ${{!useCycles?'active':''}}" type="button" onclick="setVideoEngine('mujoco')">MuJoCo Dual-Cam</button>` : ''}}
            <button class="play-chip" type="button" onclick="STATE.inspPersona='${{flipP}}'; renderInspector(); renderMatrix();">⇄ Flip to ${{flipP}}</button>
          </div>
          <div style="display:flex; gap:4px; align-items:center; flex-wrap:wrap;">
            <button class="f-btn" type="button" onclick="stepVideo(-0.15)" title="Step backward ~2 frames">◀ Step</button>
            <button class="f-btn" type="button" onclick="stepVideo(0.15)" title="Step forward ~2 frames">Step ▶</button>
            ${{[[0.25,'0.25×'],[0.5,'0.5×'],[1.0,'1×'],[2.0,'2×']].map(([s,lbl]) => `<button class="f-btn ${{STATE.videoSpeed===s?'active':''}}" type="button" onclick="setVideoSpeed(${{s}})">${{lbl}}</button>`).join('')}}
          </div>
        </div>
        <div class="cell-sub">${{esc(tr.meta_line)}}</div>
        ${{tr.error ? `<div class="err-box">⚠ ${{esc(tr.error)}}</div>` : ''}}
        <div class="branch-cards">${{branchCardsHtml}}</div>
      </div>

      <div class="ctx-pane">
        <div class="tab-bar">
          <button class="tab-btn ${{STATE.inspTab==='contrast'?'active':''}}" type="button" onclick="STATE.inspTab='contrast'; renderInspector();">Wanted vs. Actual Guide</button>
          <button class="tab-btn ${{STATE.inspTab==='summary'?'active':''}}" type="button" onclick="STATE.inspTab='summary'; renderInspector();">All Drawers</button>
          <button class="tab-btn ${{STATE.inspTab==='context'?'active':''}}" type="button" onclick="STATE.inspTab='context'; renderInspector();">Model Context</button>
          ${{isNoteMethod ? `<button class="tab-btn ${{STATE.inspTab==='writer'?'active':''}}" type="button" onclick="STATE.inspTab='writer'; renderInspector();">How Note Was Written</button>` : ''}}
          <button class="tab-btn ${{STATE.inspTab==='reasoning'?'active':''}}" type="button" onclick="STATE.inspTab='reasoning'; renderInspector();">Reasoning &amp; Code</button>
        </div>
        ${{tabBody}}
      </div>
    </div>
  `;
  applyPlaybackRates();
}}

function renderAll() {{
  renderWorkbench();
  renderInspector();
}}

renderAll();
</script>
</body>
</html>
"""
    out_html = REPORT_DIR / "index.html"
    out_html.write_text(page, encoding="utf-8")
    print(f"Wrote interactive Cycles PBR multi-granularity report -> {out_html} ({out_html.stat().st_size:,} bytes)", flush=True)
    return out_html


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Benchmark v4 interactive Cycles PBR multi-granularity report")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-mujoco-render", action="store_true")
    args = parser.parse_args()
    build_v4_report(workers=args.workers, skip_mujoco_render=args.skip_mujoco_render)


if __name__ == "__main__":
    main()
