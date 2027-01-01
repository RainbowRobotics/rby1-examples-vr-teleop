# WebXR teleoperation

```
headset browser --HTTPS/WSS, port 8446--> webxr_bridge.py --UDP on the same PC--> main.py --gRPC--> robot
```

`main.py --webxr` starts and stops the bridge by itself. The page is served by your PC; the headset needs no internet.

## Check the headset first

This needs no robot and moves nothing.

```bash
venv/bin/python python/webxr_bridge.py --check
```

Open the address in the headset, press **Start VR**, and look at the terminal. A line appears every 5 seconds:

```
 72.0 frames/s | gap ms p50 14 p99 21 max 35 | age ms p50 6 p99 15 | right pose OK (ray -45.0, +7.0 deg) | left pose OK (...)
```

| Value | Good | Otherwise |
| --- | --- | --- |
| `frames/s` | 72 or more | the headset or the network is overloaded |
| `gap ... max` | below 200 ms | the robot stops at longer gaps. Use 5 GHz Wi-Fi close to the access point |
| `pose` | `OK` | `UNEXPECTED`: another controller type or browser. Arms may move at a tilt; do not move a robot, report it |

Then squeeze a grip, move the hand about 30 cm forward and release. The headset shows how the arm would have moved, as `[forward, left, up]`. The arm moves relative to how the controller is held when you squeeze, so a tilted controller gives a tilted motion.

Take the headset off, or open its menu: `input paused` must appear. `input paused: no input` while you wear it means that the network stalled.

The page also offers to test the headset [around the neck](#headset-around-the-neck).

`--log FILE` writes every frame as one JSON line, for a closer look.

## Measure body tracking

Body tracking gives the operator's chest, shoulders and elbows. Browsers do not say how good these poses are: they may be seen by the cameras, or only guessed from the head and the hands. This guided measurement finds out. It needs no robot and moves nothing. Do it before you use [`--body_tracking`](#body-tracking) with a robot.

**You need** a Quest 3 or 3S (other models have no cameras for the upper body), its browser in version 40.1 or newer, a phone with an inclinometer app, and best a second person who reads the phone.

**The room**: stand at least 1 m away from desks and walls, in good light. Only one exercise uses a wall to lean on. Stand upright when the measurement begins: the headset estimates your height in the first seconds. If the body looks wrong, press the Meta button twice to reset it.

1. Browser 154.0 added a flag for high-fidelity body tracking. Open `chrome://flags` in the headset's browser, search for "body tracking", set it, and restart the browser.
2. Start the measurement and say how the flag is set. It uses an `ar` session as teleoperation does, unless you add `--session vr`.

   ```bash
   venv/bin/python python/webxr_bridge.py --check --body --high_fidelity_flag on
   ```

3. Open the address, allow body tracking when the browser asks, and press **Start VR**. The panel shows one exercise after the other: take the pose, press **A**, hold still until the next text appears. An exercise that was not done as shown is asked for again.
4. Tie the phone to the chest for "Lean", and to the upper arm for "elbow". The terminal says when to read it. Note the change from start to end for each repeat.
5. The table appears in the terminal, and all frames are in `body_check_<date>.jsonl`. That file records a person's movements: do not publish it. Stop the program and print the table again with the phone's values:

   ```bash
   venv/bin/python python/body_check.py body_check_<date>.jsonl \
     --reference lean_head_down=31,30,29 --reference lean_gaze_ahead=28,30,30 \
     --reference elbow_right=42,40,41 --reference elbow_left=40,41,43
   ```

| Check | Exercise | Limit (proposed) |
| --- | --- | --- |
| controllers | press every button, push both sticks; tracking while operating | all seen, pose as without body tracking, tracked in 99 % of the frames |
| dropouts | operate for 1 minute | body in 99 % of the frames, longest gap below 0.2 s |
| bones | all | upper arm and forearm length change by 10 % at most |
| chest: jitter | lean against a wall for 10 s | 5 mm and 1° around the 1 s average |
| chest: nodding | tilt only the head | chest tilts less than 5° |
| chest: reaching | reach forward, trunk still | chest moves less than 3 cm and tilts less than 5° |
| chest: lean | lean forward by about 30°, looking down and looking ahead | within 7° of the phone |
| shoulder: reaching | the same as chest: reaching | shoulder moves less than 5 cm |
| shoulder: straight arm | stretch both arms forward | 0.45 to 0.85 m from shoulder to controller, at most 3 cm between repeats |
| elbow | raise the elbow, the hand stays | at least 60 % of the phone |

Every exercise is done three times. The 0.5 s before and after a press of A do not count. A body that does not change at all for 0.2 s counts as missing: a browser may repeat the last pose after the tracking was lost.

Then compare:

- the flag `on` and `off`, and `--session ar` and `--session vr`. Only `ar` decides, because in `vr` the operator does not see the robot;
- `ar` three times, each with VR started anew;
- after 20 minutes of use, and after taking the headset off and on. Press **A** on the last panel to measure again in the same session. `--run N` of `body_check.py` chooses one of several measurements in a file.

In developer mode, note this line for each measurement as well. It should show whether the headset uses its cameras (IOBT) for the body. Whether it also does so for the browser is not confirmed.

```bash
adb shell dumpsys activity service com.oculus.bodyapiservice.BodyAPIService | grep IOBT
```

| Panel | Meaning |
| --- | --- |
| "Body not available" | the browser is too old, body tracking was not allowed, or the headset has none |
| "Body lost" | body tracking works, but not at this moment. Move away from desks and walls |

`--body` also works without `--check`: the packets then contain the body for your own program (see [below](#use-the-bridge-with-your-own-program)).

## First run with a robot

Add one thing at a time, with the emergency stop in your hand:

1. `--dry_run`: the robot is read, but not powered. Check the panel in the headset.
2. `--disable left_arm,torso,base`: only the right arm follows. **A still moves torso, both arms and head to the ready pose**, so keep the whole range clear at every step.
3. `--disable torso,base`: both arms.
4. `--no_torso_all_directions`: everything, but the torso follows the head only up and down and as you tilt and turn it. `--base_speed` limits the mobile base.
5. Without that option: the torso also follows the head forward, backward and sideways. Let go of the grips and left Y before you walk, or the torso goes with you to the end of its range.

## Body tracking

With `--body_tracking` the robot follows your body instead of only your hands: shoulders and hands move the arms, elbows
the arms' posture, the chest the torso, the headset the robot's head, and your steps the base.

> **Trial version.** It was used for a short time with a real headset on a Model M, but not on a Model A, and later changes
> were only simulated. The numbers in this section come from a simulated operator, in automatic tests and in the MuJoCo
> simulator of Model A 1.2 and Model M 1.3, mostly with a development build of robot software 0.12.0. A real robot can
> behave differently. Keep the emergency stop in your hand and a second person at the robot.

**You need** a Quest 3 or 3S, and an RB-Y1 Model A or M of version 1.0 to 1.3, best with robot software 0.12.0 or newer
([why](#robot-software-0106)). Use 0.12.0 or newer for the first run. [Measure body tracking](#measure-body-tracking) first. If shoulders, dropouts, bones or
controllers fail, do not use this mode. If only the elbows fail, add `--disable elbow`; if only the chest fails,
`--disable torso`.

### First run

Begin without motion:

```bash
venv/bin/python python/main.py --webxr --rby1_model m --body_tracking --dry_run
```

Then go on one step after the other, with free hands and nothing in the grippers. **Keep your hands in front of you: not at your hip, not behind your body, arms not crossed.** Right A always moves the torso, both arms and the head to the ready pose.

| Step | Add to the command | Try |
| --- | --- | --- |
| 1 | `--dry_run` | everything. The terminal prints the targets once per second; the robot stays where it is, so they begin there and not at the ready pose. With hanging arms it says "CLOSE: ..." with the names of the links, and the targets may not move |
| 2 | `--disable right_arm,left_arm,elbow,head,base` | left Y: the torso. Right B, and covering the headset's view of your body |
| 3 | `--disable torso,elbow,head,base` | one arm, then both. Squeeze again with the hand at another place |
| 4 | `--disable elbow,head,base` | both grips, then left Y |
| 5 | `--disable base` | head and elbows |
| 6 | `--base_speed 0.1` | sticks with a grip; the base can stop for a moment when you squeeze the other one. Then left X and slow, small steps |

Raise `--torso_max_pitch` only after that, in steps: 35, then 45.

`--body_tracking` cannot be combined with `--whole_body`, `--cartesian_position` or `--no_torso_all_directions`. The torso always follows the chest in all directions.

### Start

1. Allow body tracking when the browser asks. Face the way you want to work, 1 m away from desks and walls.
2. Clear the robot's surroundings. **Stretch both arms straight forward, press right A, and keep them out** until the robot moves, about 1 second. This measures your arms. If the robot does not move, the panel says why.
3. The robot goes to the ready pose. If an arm does not get there, it tries again, up to three times. Bring your hands to where you want to work.
4. Squeeze a grip. The arm stays where it is, and from there it follows your hand.

Before the first squeeze you should know:

- **When you squeeze again, the arm moves to your hand by itself, even if your hand is still**, within about 2 seconds. Before you squeeze, bring your hand to where the robot's hand is.
- **An arm can touch the torso.** The program holds the arms back near it and stops an arm that is about to touch it. That is no guarantee, because the way that the robot chooses to your hand can lead through the torso. In the simulator, with the hands close to the body, the last 17 runs of 3 to 5 minutes (both models, both versions of the robot software) had an arm in it once, by 0.1 cm for 0.7 seconds. With earlier versions of the program it went up to 2.6 cm into it, with robot software 0.10.6 up to 11 cm, and other motions can still lead there. **Keep your hands away from your chest and your hip, and do not lean or turn over them.** The program knows neither the grippers nor what they hold.
- **The two arms can hit each other. Nothing keeps them apart**, because two hands have to be able to work on one thing. With Model M they can touch when its hands are less than about 0.25 m apart, with `--disable elbow` or the headset around the neck already at about 0.5 m, and those of Model A around the neck at about 0.4 m. Do not cross your arms.
- **To stop, press right B. It stops sooner than letting go.** After you have opened the grip an arm still goes on for some centimetres ([how far](#how-far-the-robot-still-moves)). After right B, a fault or the end of the program the robot holds its arms stiffly: **a person or an object at the arm can then not push it away.** Keep everybody out of the reach of the arms.
- **When the torso begins to follow again, it goes to your posture by itself**, by about 10° or 5 cm per second. That is so after both grips, left Y or left X. Its lean and its height always belong to yours as they did at the first squeeze after right A, so stand upright then; when you stand upright again, so does the robot. Its place and its turn go on from where it was. When you often bow while it does not follow, its place can shift by up to about a centimetre each time. Right A brings it back.
- **Let go of the grips before you walk**, or press left X to take the base along (Model M). Press it again when you have arrived. **No button is held while you walk, so the base follows until you switch it off:** do that before you put the controllers down or take the headset off.

### Controls

| Hold or press | The robot |
| --- | --- |
| **Right A**, arms stretched forward | measures your arms, moves to the ready pose, then follows you |
| **Right B** | stops, at any time |
| **Right grip** / **left grip**, held | that arm goes to where your hand is, seen from your shoulder; its elbow follows yours |
| **Both grips**, held | the torso also follows your chest: up and down, forward and backward, sideways, leaning and turning |
| **Left Y**, held | only the torso follows; the hands keep their place in front of the chest. Works after each arm was squeezed once |
| **A grip**, held, and look around | the robot's head turns with the headset |
| **A grip**, held, and a **stick** | drives and turns the base. Without a grip the sticks do nothing |
| **Left X**, pressed | the base follows your steps and turns until you press X again. Letting go of X does not stop it; right B stops everything. The torso stays as it is, also while you hold both grips. No grip is needed; an arm follows as well while its grip is held. The sticks count again once both have been in the centre (Model M only) |
| **Triggers** | grippers, as without body tracking |

### Messages

The panel begins with "Stopped" instead of "Ready" when the robot has stopped without being asked to. The message below it says why.

| Panel | What to do |
| --- | --- |
| "Arm length not measured" | hold both arms straight forward, the controllers in view, and keep them there after right A |
| "The headset does not see your body" | face forward, step away from walls and desks, press right A again |
| "The start was broken off" | the headset was paused or its connection was lost after right A. Stretch both arms forward, press right A again |
| "An arm stays away from the ready pose" | nothing follows yet. Look for what holds the arm back: something in its way or a load in its hand. Without it, right A starts as usual. If the arm still stays away, right A starts from where the arms are |
| "An arm is held almost straight" | nothing follows. From such a posture the robot would stop itself with a fault. Remove what holds the arm, then press right A again |
| "The arms do not come to rest in the ready pose" | nothing follows yet. Look at the robot, then stretch both arms forward and press right A again |
| "The robot did not start following" | stretch both arms forward and press right A again. If the message stays, start the program again |
| "Body lost", "Not following" | release the grips, then squeeze again |
| "The headset is not tracked" ([around the neck](#headset-around-the-neck)) | hold still, more light, nothing in front of the cameras, then press right A again |
| "Headset lost or moved too fast" | release **both** grips, then squeeze again |
| "The robot cannot tell where you face" | hold **both** arms straight ahead, not to one side, your hands as far apart as your shoulders and both controllers in view, then press right A. The headset must hang at your neck |
| "Your hands are too high, or the headset is too low" | hang the headset around your neck, hold both arms straight ahead at the height of your shoulders, then press right A |
| "Stand upright" | you were bent after the ready pose, or the headset has slipped. Stand upright, stretch both arms forward, press right A |
| "The headset is too low" | it lies somewhere, or you are bent too far. Hang it up, stand upright, squeeze again. If it came after right A, press right A again |
| "The headset has moved away from your hands" | hang it around your neck, stretch both arms forward, press right A. It also comes when you make a step of more than about 20 cm and keep your hands where they were |
| "The headset was lifted" | hang it up, stretch both arms forward, press right A. It also comes after standing up from a chair and after climbing a step |
| "VR was started again or its view was reset" | hang the headset around your neck, stretch both arms forward, press right A |
| "The way to wear the headset has changed" | stretch both arms forward, press right A |
| "Squeeze the grip of each arm once before Y" | do so; Y works afterwards |
| "You have turned ..." | release both grips, hold still for a moment with your hands in front of you, then squeeze again: the way you face then becomes forward. It comes when you have turned while an arm follows, or when you squeeze while you turn |
| "No new data from the robot" | the program asks for the data again every second. Check the network to the robot. When the message is gone, squeeze again, or press right A if nothing had started. If it stays, start the program again |
| "An arm is close to the robot's body and can touch it" | move that hand away from your chest or hip, or turn back. The program can hold the arm there for up to a second |
| "Squeezing a grip moves that arm to your hand" | a reminder: bring your hand to where the robot's is, or keep its way free |
| "The base follows your steps" | a reminder while the base follows: keep the floor around you free, and press left X to stop it |
| "The base has stopped following you" | hold still for a moment, then press left X again. If you do not want the base to follow, release both grips and squeeze them again: until then the torso waits, so that it does not take up your steps. It comes after your body, the headset or the controller was lost, when the base stays more than 0.6 m or 60° behind you, or when you have turned |
| "The torso cannot reach this posture" | lean less, or do not crouch so low |
| "A hand stays behind" | the arm is at the end of its range. Bring your hand lower, or closer to the front of your chest. If the robot's hand still stays behind when yours is back in front, press right B, look at the robot, stretch both arms forward, press right A |
| "An arm does not get to your hand" | your hand has been within its reach for some seconds, but the arm is held by one of its joints. Press right B, look at the way to the ready pose, stretch both arms forward, press right A |
| "An arm has turned over" | its elbow is on the wrong side and does not come back by itself. Press right B, stretch both arms forward, press right A: the arm goes to the ready pose. Look for its way first. It can happen after your hand was behind, above or beside your shoulder |
| "An arm is close to a posture in which the robot stops itself" | move that hand back the way it came. It can also appear for a raised, nearly straight arm that is not in danger |
| "The robot stopped following: ..." | the robot itself ended the command of the named part, for the fourth time within a minute. Stretch both arms forward and press right A to start again from the ready pose |
| "The robot does not listen to this program any more" | another program or person may have taken the robot over, or the connection to it was interrupted. Agree with them, then stretch both arms forward and press right A |
| "The robot has stopped itself with a fault", also after "An arm came to a posture that the robot does not allow" | look at the robot, and for what holds an arm. Then stretch both arms forward and press right A: it resets the fault and moves the robot to the ready pose. When a fault came while nothing followed, the first right A only shows this message |
| "NO ANSWER FROM THE ROBOT PROGRAM" | see [Troubleshooting](#troubleshooting) |

### Details

- **The arm is measured from the shoulders.** When the torso has reached the end of its range and you lean on or turn on, the robot's hands come closer to its chest.
- **The robot's hand cannot come as close to the shoulder as yours.** It stops where the robot's elbow is bent as far as it goes.
- **Do not move a hand behind your shoulder or behind your back.** The robot's upper arm can then turn over, by half a turn, and stay so when your hand is in front again ("An arm has turned over").
- **A hand above the shoulder can stay behind yours**, and so can a hand beside the head or behind the body. The panel then says "A hand stays behind". Sideways, the robot's upper arm does not go above the shoulder: farther up, the robot can come to a posture that it does not allow, and stops itself. **With your hands raised in front of you the robot's elbows can still be higher than its shoulders**, by up to 28 cm (computed). With versions 1.0 to 1.2 the arms also stay a little more bent than with 1.3 and the hands turn less far, for the same reason.
- **The robot's hand turns less far than yours**, with version 1.3 much less. At the end of its wrist it keeps its place and stops turning. With your elbow or hand at another place it can turn farther.
- **When the two arms come close to each other, the elbows stop following yours** and take the robot's own posture, so that they do not push the arms together. The hands go on, but with version 1.3 they can then be up to 3 cm off. At a hand distance of about 0.4 m (version 1.3) or 0.3 m (versions 1.0 to 1.2) about half of your elbow motion is left.
- **You can work in any direction.** Right A makes the way you face the robot's forward. If you turn or walk to another place later, release both grips, face the new way, hold still for a moment and squeeze: from 30° on, the way your shoulders face then becomes forward, and the robot moves as if you had not turned. Do not squeeze with your upper body twisted to the side: a bow would then lean the robot sideways. If that happens, release the grips and squeeze again, or press right A.
- **The robot sometimes ends the command of an arm or of the torso by itself**, without a reason in your motion, in the simulator every one to four minutes. The program then opens a new command stream within about 0.1 s, and you can go on. An arm or a torso that was more than 10 cm or 30° behind its target does not go on by itself: squeeze again. After three times within a minute the program stops instead. If somebody else stops the robot within about 0.2 s after such an end, the program does not notice it and goes on.
- **The program also opens a new command stream itself** when you squeeze a grip while a joint of that arm is near the end of its range, in the simulator 3 to 19 times in 10 minutes of work. A base that is driving then stops for a moment and goes on within about 0.6 s. A stop by another program in this moment can be missed too, so look whether the robot has stopped, and repeat it if not. Right B is not missed.
- **The robot can stop itself with a fault**, Model A and Model M alike, for example when an arm comes to a posture that it does not allow ("Singularity"). Then nothing moves until you start again: look at the robot, clear the way, stretch both arms and press right A. The program keeps the arms out of such postures, but a robot has other reasons for a fault too.
- **The arms are soft only while they follow you.** Then they give way to a push.
- The torso's target moves at up to 0.3 m/s and 45°/s (the torso itself can be faster for a moment, up to 0.45 m/s in the simulator), forward to 0.30 m (Model A 0.15 m), less while the base drives. Within this range it still cannot take every posture: "The torso cannot reach this posture" means that it keeps the lean and stays higher than you.

#### How far the robot still moves

After a grip was opened or your body was lost, an arm that is still on its way goes on for a little and stops there. An arm that has arrived stays where it is. Measured in the simulator at the end of fast hand motions, both models:

| | Hands move on | Until rest |
| --- | --- | --- |
| Grips opened, robot software 0.12.0 | 6 to 12 cm, 13 cm while your whole body moves | 0.1 to 1.7 s |
| Grips opened, 0.10.6 | 8 to 9 cm | 0.9 to 2.8 s |
| Body or headset lost, 0.12.0 | 10 to 39 cm (Model M), 33 cm (Model A): an arm goes on for up to a second without your body | 0.2 to 1.5 s. The torso of a Model A can sink for some seconds more |
| Body or headset lost, 0.10.6 | 17 to 36 cm | 1.8 to 4.5 s |
| Headset [around the neck](#headset-around-the-neck) lost, 0.12.0 | 9 to 22 cm | 0.2 to 2.1 s |
| Headset around the neck lost, 0.10.6 | 11 to 14 cm | 1.0 to 1.9 s |
| **Right B** | **2 to 12 cm** | the robot holds where it is |

#### Robot software 0.10.6

The mode works with it, but the arms are slow: no joint of an arm turned faster than 49°/s in the simulator. The robot's hands are then about 0.5 to 0.7 s behind yours (0.2 to 0.3 s with 0.12.0), and more than 10 cm off for 28 to 79 % of the time in fast motions (Model M). Move slowly. After the robot has ended a command by itself you have to squeeze again nearly every time: in 10 of 12 cases a part was too far behind to go on, against 10 of 68 with 0.12.0. The arms also come closer to the torso: in 10 minutes of ordinary work with Model M once to 0.6 cm, against 3.8 cm with 0.12.0.

## Headset around the neck

With `--body_tracking` the page asks how you wear the headset: **On the face**, the usual way, or **Around the neck**.
Around the neck you look at the robot directly, for example during long work. The choice is made before **Start VR**, holds
until you leave VR, and is then "On the face" again.

> **Trial version.** It was used for a short time with a real headset on a Model M, but not on a Model A, and later changes
> were only simulated. The numbers in this section come from a scripted operator, in automatic tests and in the MuJoCo
> simulator of Model A 1.2 and Model M 1.3. How well the cameras see your hands from there, and how much the headset
> swings, was not measured. [Test it without a robot](#test-it-first) first.

| | On the face | Around the neck |
| --- | --- | --- |
| The robot's head | looks where you look | keeps its gaze: when the torso bows, `head_1` turns back by as much |
| The torso follows | your chest | the headset on your chest |
| Your shoulders are | measured by body tracking | estimated from the headset |
| Elbows | follow yours | the robot chooses them |
| Left X: your steps and turns are read from | your neck and your shoulders: looking down or aside moves nothing | the headset alone. A bow moves it too, so stand upright while the base follows |
| Messages | panel in the headset | sound, vibration and the PC's terminal |
| **Taking the headset off** | **stops the robot** | **Open both grips and press right B first.** Its sensor is covered, so nothing else stops the robot for certain |

### Prepare the headset

1. **Keep it awake.** Cover the sensor between the lenses with tape. Otherwise the headset falls asleep within seconds after you take it off. Meta Quest Developer Hub can switch the sensor off too (Device Actions, Proximity Sensor), but it comes back some minutes after the program is disconnected.
2. Open the page, choose **Around the neck**, press **Start VR**.
3. Hang the headset around your neck: high, close under the chin, upright, the cameras forward. It may hang a little askew. Tighten the strap or clip the headset to your clothes: if it swings, the robot's torso and hands swing with it.
4. Keep your hands in front of the headset, where its cameras see the controllers.

**Take the tape off when you are done.** As long as the sensor is covered, taking the headset off does not stop the robot, also when you wear it on the face again. It also runs the battery down.

### Test it first

```bash
venv/bin/python python/webxr_bridge.py --check
```

There is no robot in this check, and the page says so. Choose **Around the neck**, press **Start VR**, hang the headset up, hold both grips and move your hands through the whole range in which you want to work, for some minutes. Every 5 seconds the terminal shows, on one line:

```
around the neck: visible for 185 s, longest gap 0.1 s | headset tracked 100.0 %, longest loss 0.0 s
  | right hand tracked 99.6 %, longest loss 0.2 s, seen 18 to 61 cm away and -42 to +8 cm high | left hand ...
```

| Value | Good (proposed) | Otherwise |
| --- | --- | --- |
| `visible for` | as long as you work. The line appears once more when the headset falls silent or VR ends. After more than 2 s of silence the values begin anew | the headset fell asleep: cover the sensor |
| `longest gap` | below 0.2 s | network, or the headset paused |
| `headset tracked` | 100 % | more light, nothing in front of the cameras |
| `right hand`, `left hand` | 99 %, longest loss below 0.2 s. Counts only while that grip is held | keep the hands within the distance and height that are shown; hang the headset higher or straighter |

### Sound and vibration

Both controllers vibrate in the rhythm of the sound.

| You feel and hear | Meaning |
| --- | --- |
| short, long, rising | teleoperation has started |
| 1 long, falling | stopped, or not started after the ready pose. The terminal says why |
| 3 short | a message: a start or a squeeze is refused, or you have to do something. The text is in the terminal. While the robot follows, a reminder is heard once |
| 3 long, low | connection or tracking lost: network, headset asleep or in its menu, headset or a controller in use not tracked. Without controllers there is only the sound |
| 1 short | it is back. Release the grips, then squeeze again |
| 2 short, rising | the base follows your steps now (left X) |
| 1 long and 1 short, falling | the base does not follow you any more, because you have pressed left X |
| the same, then 3 short | the base has stopped following you by itself, or could not begin. Hold still, then press left X again |

The three signals of the base come every time, because no button is held while it follows.

The terminal shows the same as lines that begin with `Robot:`.

### Drive

As in [Body tracking](#body-tracking), with a second person at the robot and the emergency stop in your hand:

1. Stand upright, stretch **both** arms straight ahead, your hands as far apart as your shoulders, and press **right A**. The direction from the headset to your hands becomes the robot's forward. Arms that point 30° or more to one side are refused, smaller errors can pass.
2. **The robot moves to the ready pose without a grip, and up to three times if an arm does not get there.** A pause does not mean that it is over. Only right B stops that. Stay upright until the sound for "teleoperation has started".
3. Now it follows only while you hold a grip or left Y: a grip for each arm, both grips for the torso too. Only the base (Model M) needs no held button: left X switches it on, and off again. **Begin with both grips and a small bow.** If the robot leans to the side, press right B and start again with straight arms.
4. **Open both grips and press right B before you touch the headset, also with only one hand. After you have hung it up again, press right A.**

What to know:

- **Do not rely on the program to notice that you have taken the headset off.** It stops the robot when the headset gets 15 cm higher or 50 cm lower than at right A, jumps, falls faster than 1.5 m/s, or moves to any side within 1.5 seconds while the hands with a squeezed grip stay: more than 20 cm from all of them, or more than 30 cm from one of them. It lets nothing start while the headset is more than 35 cm lower. In the simulator 22 of 24 removals at the same height, in 0.8 to 1.4 seconds and with hands that stay on squeezed grips, were noticed, after about 0.7 seconds. When a hand that still holds its grip takes the headset away, it was 15 to 17 of 20, with both models and both versions of the robot software. Not noticed were a headset that slides down to the belly or is turned to the back, one that both hands bring to the eyes and, with hands that still moved, one that both hands took off forward and down or the right hand took to the right. The robot's hands then moved by up to 54 cm. **A headset that you take off slowly, in 3 seconds or more, or with open grips, can go unnoticed too**: with open grips nothing moves, but the next squeeze moves the robot's hand, mostly by 7 to 25 cm, at most by 69 cm (Model M) and 58 cm (Model A) in the simulator.
- **Take your hands along when you step aside.** A step of more than about 20 cm with hands that stay in the room looks like a headset that is taken off, and stops the robot.
- **Keep your hands in front of your body, not above or behind your shoulders.** In this mode the robot chooses its elbows itself, and its upper arms do not turn all the way, so that they do not turn over. After a fast motion behind the shoulder a hand can therefore stay 20 to 50 cm behind yours, also when yours is in front again. If that lasts, press right B, look at the robot, and start again with right A. The message "An arm does not get to your hand" says the same.
- **Keep your hands at least 0.6 m apart with Model M, and 0.5 m with Model A.** Nothing keeps the two arms from each other, and in this mode their elbows do not follow yours. In the simulator the arms touched with the robot's hands up to 0.51 m (Model M) and 0.38 m (Model A) apart.
- **Face forward again before you open the grips.** The torso stays as it is when you open them. When it is turned by more than 30° against you, the next squeeze takes the way you face as the way of its chest. Your hands have to be in front of you then, or nothing follows.
- **Right A does not notice every wrong place.** A headset on a table, on a chair or beside you was refused. On a shelf in front of you or behind you, 1.05 or 1.8 m high, it was accepted. Your steps then move the robot's torso: 17 cm (Model M) and 2 cm (Model A) for a walk of 50 cm.
- **It does not notice either when the headset is on your face.** Every look around would then move the torso. The panel in the headset says "Headset around the neck".
- If you sit at right A and stand up, press right A again. The same goes for a step or a platform, after leaving VR, and after resetting the view.
- A deep crouch or bow, 50 cm lower than at right A, stops the robot too. Stand up, open both grips, squeeze again.
- For exact work bow first, then squeeze. While you bow, the hands of the robot drift, by about 6 cm at 30° (computed), because your shoulders are only estimated. When you turn they stay.
- With robot software 0.10.6 the robot's hands are 0.6 to 0.8 s behind yours. Move slowly.
- The lower the headset hangs, the earlier the robot's arms are at the end of their reach when you raise your hands above the shoulders.
- Open one grip before you walk, or the torso goes with you to the end of its range.

## Start at boot

```bash
PYTHON=venv/bin/python scripts/install_autostart.sh --rby1_model m   # any main.py options
```

The page is then ready after every boot of the UPC, with the same PIN each time. The robot stays unpowered until you log in and press **Start VR**. When the robot loses power or faults, the program starts again on its own: log in and press **Start VR** again. (With `--body_tracking` it goes on after a minor fault: the page says so, and the next right A resets it.) Anyone who knows the PIN and reaches the page can move the robot; delete `~/.rby1_webxr/pin` and restart the service for a new one.

## With the robot's hotspot

The robot forwards its hotspot to the UPC, so no access point is needed. Connect the headset to the hotspot (the SSID is on the robot's web page) and open `https://192.168.30.2:8446`. The headset may warn that this Wi-Fi has no internet; stay connected. The hotspot replaces the robot's Wi-Fi connection while it is on. Choose its 5 GHz band where the robot can use it.

## What stops the robot

| Event | Arms and torso | Base |
| --- | --- | --- |
| Right B | control stream ends | stops |
| Headset off (not while its sensor is covered, see [around the neck](#headset-around-the-neck)) or menu open, page closed, no data for 0.2 s | hold their pose | slows to a stop |
| Controller not tracked | that arm and the torso hold their pose and follow again only after a new squeeze | stick still works. With `--body_tracking` the stick of that controller stops too, and counts again once you have let go of it or squeezed that grip again |
| With `--body_tracking`: body not tracked for 0.2 s, or it jumps | the torso gets no new targets, the arms none after 1 s, and the robot comes to rest behind them ([how far](#how-far-the-robot-still-moves)); both follow again only after a new squeeze | steps stop moving it at once, the stick when the arms get no new targets |
| Headset [around the neck](#headset-around-the-neck): not tracked for 0.2 s, jumps, falls faster than 1.5 m/s, or gets 50 cm lower than at right A | torso and arms stop at once; both follow again only after **both** grips were opened | stops |
| Headset around the neck gets 15 cm higher than at right A, or moves more than 20 cm away from hands that hold a grip and stay (30 cm if only one of them stays) | the same, but both follow again only after right A | stops |
| Headset around the neck: VR was started again, or its view was reset | hold their pose and follow again only after right A | stops |
| Another choice of how to wear the headset | hold their pose, and teleoperation ends. Right A starts it again | stops |
| With `--body_tracking`: no new data from the robot for 0.2 s | hold their pose and follow again only after a new squeeze | stops; the sticks count again once they have been released |
| With `--body_tracking`: the robot ends the command of one part by itself | all hold their pose for about 0.1 s and go on ([when not](#details)). The fourth time within a minute, control ends until right A | stops for a moment, then drives on while the stick is held |
| With `--body_tracking`: the robot stops itself with a minor fault, for example "Singularity" | hold their pose stiffly until right A | stops |
| The robot loses its power or its servos, its control is switched off, or it has any other fault (without `--body_tracking` a minor one too) | the program ends, after a loss of power about 2 seconds later | stops |
| `main.py` ends, or stands still, for example because the robot does not answer | command expires after 1 s | command expires after 0.5 s |

No button of the headset cuts the motor power. Only the emergency stop does.

With `--body_tracking` the sticks stop together with the arms that follow. The grip of an arm that is switched off with `--disable` follows nothing: while it is held, the sticks go on moving the base although the body or the headset around the neck is lost. Open that grip to stop, or let go of the sticks.

A soft arm becomes stiff where the control stream ends: a person or an object at the arm can then not push it away. None of this replaces the emergency stop.

## Security

- The page uses HTTPS with a certificate that is created once per PC in `~/.rby1_webxr`. Browsers do not know it, hence the warning. To use your own, replace `cert.pem` and `key.pem` there.
- A new 6-digit PIN is made at each start. After 5 wrong PINs, logins are blocked for one minute.
- One operator at a time. Another one can connect once the first page is closed.

## Installation without internet

On a PC with internet and the same CPU type, Python version and operating system:

```bash
pip download -r python/requirements.txt -d wheels
```

Copy the repository with `wheels/` to the robot's UPC, then:

```bash
python3 -m venv venv
venv/bin/pip install --no-index --find-links wheels -r python/requirements.txt
```

## Troubleshooting

| Problem | Solution |
| --- | --- |
| The address does not open | Type it with `https://`. Same network? Open the port: `sudo ufw allow 8446/tcp`. Guest networks often block devices from each other. |
| Several addresses are printed | Use the one in the headset's network. |
| "This browser has no WebXR" | Open the page in the headset, with `https://`. |
| Start VR stays grey | Enter the PIN first. |
| "Another operator is connected" | Close the other page. |
| "Robot program is not running" | `webxr_bridge.py` was started alone. Use `main.py --webxr`. |
| "could not start: ... address already in use" | Another copy is running, or choose another `--webxr_port`. |
| "NO ANSWER FROM THE ROBOT PROGRAM" | `main.py` has stood still for a second, mostly because the robot does not answer. **Right B still ends the control of the robot**; the panel says when it has. If the robot moves and does not stop, use its emergency stop. With `--body_tracking` the program goes on by itself when the robot answers again; then squeeze again. Without it, end the program with Ctrl+C, or with Ctrl+\ if that does nothing, and start it again. |
| An arm does not follow | Release the grip once, keep the controller in the headset's view and squeeze again. |

## Use the bridge with your own program

`webxr_bridge.py` speaks the Unity app's protocol. Send `{"ip": "127.0.0.1", "port": 5005}` to UDP `127.0.0.1:6000` every 0.5 s, and it sends JSON packets to that port. An optional `"status"` object tells the headset what to show: `{"state": "starting" | "ready_pose" | "press_a" | "teleoperation" | "stalled", "right": bool, "left": bool, "torso": bool, "dry_run": bool}`, and optionally `"note"`, a line of text below them, `"stopped": true` when that note says why control has ended, `"base": bool` for whether the base follows the operator's steps, and `"base_losses"`, how often that has ended or was refused without left X. Without a state it shows teleoperation. With `--body`, a packet also has `"body"`: `[x, y, z, qx, qy, qz, qw]` for each of nine joints. The key is missing while there is no body. `"wear": "neck"` means that the headset hangs around the neck, and `"origin"` is then a number that changes when VR starts again or resets its view: poses from before do not compare with later ones. Both keys are missing otherwise. `"stops"` counts how often right B was pressed since the bridge started; it is missing before the first time. A receiver that has lost packets finds out with it that it missed one. See [`vr_input.py`](../python/vr_input.py) for the packet format and the safety rules a receiver should keep.
