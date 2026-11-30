# Animated pedestrians and MetaHumans

The simulation's pedestrians are kinematic capsules moved by the scenario (`nyc_scenario.py`); renders draw a character
in place of each. Two crowds draw them:

* **v1** (`scripts/demo/people.py`, the default; all published results): Isaac Sim's People characters with one walk
  cycle and one idle, the cycle played at a fixed stride length (slow walkers move their legs in slow motion) and the
  facing snapped towards the direction of motion.
* **v2** (`src/g1_patrol/humans`): `G1_PATROL_PEOPLE=v2` selects it in every script that draws people (demo, film, the
  benchmark's renders, the camera environments); `scripts/bench/run.py` records the choice in `config.json`.

The episodes are identical under both: only the drawing changes. Policies and controllers that see rendered images
(the camera student, the foundation models, the camera tracker) do see different images, so results with v2 are not
comparable with published v1 results without a re-run.

## What v2 does

| | v1 | v2 |
|---|---|---|
| Gait | one walk cycle, fixed stride | 5 motion-capture cycles (0.55–1.4 m/s, Isaac Sim's motion library), blended phase by phase; cadence and stride grow with speed; shorter steps below 0.55 m/s |
| Feet | slide when speed changes or the facing turns | locked to the ground while down (two-joint IK of the legs) |
| Facing | snaps (up to 1,700°/s) | follows the smoothed velocity at up to 220°/s, faster (to 720°/s, with steps) for sudden reversals |
| Styles | – | 7 upper-body styles from 100STYLE: on the phone (left/right, with a phone), hands in pockets, arms folded, arms behind the back, proud, slumped |
| Idles | one loop | 9 (Isaac Sim's idles and 100STYLE's stationary idles), matched to the style |
| Attention | – | pedestrians who notice the robot (the scenario's `ped_aware`) turn their head towards it within 5 m |
| Characters | Isaac Sim's 10 People | the same, and any imported character (MetaHumans, FBX/glTF/USD humanoids) |

On the benchmark's traced episodes (`logs/bench_film`), the median speed of a planted foot fell from 8.2 to 1.8 cm/s and
steps with more than 10 cm/s of sliding from 39% to 14%; character-frames moving backwards relative to their facing:
6 (v1) and 2 (v2) of 10,401.

## Building the motion libraries (once)

```bash
python -I scripts/assets/build_people_motions.py   # ~/.cache/g1_patrol/people_motions/<character>.npz
```

Downloads Isaac Sim's People characters, biped skeleton and motion-library clips, and the 100STYLE retarget (4.7 GB
archive; `--style_zip` reuses a local copy). Nothing is redistributed.

## MetaHumans

MetaHumans need an Unreal Engine 5 project with the MetaHumans in it (MetaHuman Creator, in-editor since UE 5.6, or
Fab/Quixel Bridge for older ones). Since UE 5.6, MetaHumans may be used outside Unreal Engine under the standard UE
EULA; raw MetaHuman assets must not be redistributed, so they stay in local caches like the NVIDIA assets.

1. **Export in Unreal** (Editor, Output Log, `Python` command line; enable the *USD Importer* plugin for USD):

   ```
   py "<repo>/scripts/assets/ue/export_metahumans.py" --out "D:/mh_export"
   ```

   Every `BP_*` under `/Game/MetaHumans` (or `--assets /Game/MetaHumans/Ada/BP_Ada ...`) is written to
   `D:/mh_export/<Name>/`: each skeletal mesh component (body, face, clothing) at its level of detail (`--face_lod 2`,
   `--body_lod 1`) with its materials baked into textures, the hair cards of each groom (`--cards_lod 2`) with their
   textures, and a `manifest.json`. `--format fbx` works without the USD plugin, with plainer materials.

2. **Import here** (copy the folder over first):

   ```bash
   python scripts/assets/import_character.py --name Ada --inputs /data/mh_export/Ada
   ```

   Every part is bound to the body skeleton (the face's facial joints replaced by the head: a neutral face that
   follows the head), unskinned meshes (hair cards) follow the head, everything in metres and +z up, materials as
   UsdPreviewSurface with copied textures, hair cards with a cutout hair material from the groom's color:
   `~/.cache/g1_patrol/characters/Ada/Ada.usda` (`$G1_PATROL_CHARACTERS`). Its motion library is built too (the gait
   cycles, styles and idles retargeted onto the MetaHuman skeleton).

3. **Check** it walking next to the others:

   ```bash
   python scripts/demo/people_lineup.py --out lineup.mp4 --characters Ada F_Business_02 --styles "" OnPhoneLeft
   ```

4. **Use**: characters imported into `$G1_PATROL_CHARACTERS` join the crowd (weight `G1_PATROL_PEOPLE_EXTRA_WEIGHT`,
   default 2 against Isaac Sim's characters' 0.3–4); `G1_PATROL_PEOPLE_ONLY=Ada,Taro,...` draws only those. With
   Isaac Sim's characters alone, every pedestrian is the character, with the clothing colors, that v1 draws for it, so
   that v1 and v2 differ only in motion.

## Animations of one's own (UE4/UE5)

```
py "<repo>/scripts/assets/ue/export_metahumans.py" --out "D:/mh_export" --animations /Game/Pedestrians --no-metahumans
```

```bash
python -I scripts/assets/build_people_motions.py --motions /data/mh_export/animations
```

Walks (names with walk/jog/stroll) give gait cycles, preferred over the built-in ones at the same speed (root motion
or in place); idles (idle/stand/wait/talk/phone/text) join the idles; `motions.json`'s `"kinds"` (clip name -> `walk`,
`idle` or `skip`) overrides the names. UE4 mannequin, UE5 mannequin and MetaHuman skeletons are recognised; clips are
retargeted onto each character (rest-pose differences such as T- against A-poses included).

## Checks

* `tests/test_humans.py`: quaternions, skeleton profiles and canonical frames, retargeting (onto itself; T-pose to
  A-pose), two-joint IK, the animator's turning rules, merging a body and a face (other units, other up axis).
* `scripts/bench/film.py --people v2` and `scripts/demo/nyc_demo.py` print the clip check (people appearing, vanishing
  or moving backwards in view); `scripts/demo/people_lineup.py` renders characters and styles on a scripted course.

## Credits

* 100STYLE: I. Mason, S. Starke, T. Komura, "Real-Time Style Modelling of Human Locomotion via Feature-Wise
  Transformations and Local Motion Phases", PACMCGIT 5(1), 2022 (CC BY 4.0); retargeted by D. Holden
  (`orangeduck/100style-retarget`, CC BY 4.0).
* Isaac Sim 6.1 People characters, biped skeleton and motion library: NVIDIA (not redistributed).
* Two-joint IK after D. Holden, "Simple Two Joint IK".
