# Earned autonomy

Frozen: 2027-01-02 14:27 (UTC)

## The question

A robot starts work at a new site. At first a person watches every job. When may the person leave?

**The idea:** the robot may work alone only in those tasks and places where its world model's past predictions have come true. (A world model is an AI that imagines what will happen when a robot acts.)

**The plain alternative:** count how often the job was done, and measure by how much it missed.

So the question is: **after the same number of watched jobs, does the record of the predictions tell better than simpler records where the robot may work alone?**

The verdict looks at the cost when each way picks its own moment to let the robot go. A table in which all ways decide after the same number of watched jobs is reported beside it.

**Words used here**
- **Site:** a place, with its own table, camera, light and products.
- **Kind of job:** a task, for example "push a ball to the goal".
- **Cell:** one kind of job at one site. Permission is given cell by cell.
- **Record:** what is known about a cell after the watched jobs.
- **Cost:** watching one job costs 1. A failure that nobody watched costs 30. So it pays to leave a cell alone when fewer than 1 in 30 jobs fail.
- **The score:** what the first 100 jobs of a cell cost, in watched jobs. "1 job in 100 cheaper" means that a way costs one watched job less for 100 jobs.
- **Interval:** the true number most likely lies in there (95%). The sites are drawn again 10,000 times.
- **Clearly:** the whole interval is on one side of zero.

**Why 30?** If somebody needs 10 minutes to put things right after a one-minute job, a failure costs about as much as 10 watched jobs. If it breaks goods for $50, it costs about 100 (a watched hour at $24 to $30). 30 lies between them. 10 and 100 are reported too. All three are assumptions. Injuries are left out: no test of this size can say anything about them.

**The person comes back.** Somebody has to put a failure right, so somebody knows about it. After 2 unwatched failures in a cell the person comes back and watches the rest (after 5 if a failure costs 10, after 1 if it costs 100). In practice these numbers were the cheapest for the main rival, or within 0.1 watched job of it. They are the same for all ways. "Permission for good", where nobody ever comes back, is scored as well.

## What is already known

[EVIDENCE.md](EVIDENCE.md) has the sources. In short:
- We found nobody who compared the two kinds of record at the same number of watched jobs.
- A record per place that decides "alone or with a person" is not new. Oxford did it in 2016 for a car's pedestrian detector.
- **The trap:** if a robot plans with its world model, the last prediction error is nearly the same as the distance by which it missed the goal. Then a ruler does the job of a world model. So the ruler is a rival here, and one of our two robots doesn't plan with the model.
- Statistics says that little is left to gain from 20 or 40 watched jobs on. So every way may decide after 1, 2, 3, 5, 7, 10, 15, 20, 30, 40 or 60 watched jobs.

## The simulated world

**In simulation.** "Reality" is a physics simulator (MuJoCo). All the robots see is a picture of 64 x 64 dots.

- **The job:** a paddle pushes an object to a goal on a small table, in up to four pushes. After each push the robot looks again. The job is done if the object stands less than 20 mm from the goal.
- **Eight kinds of job:** a flat object, a tall one, a ball, a tower that can topple, a wall in the way, a patch of ice, a second object, and a goal close to the edge.
- **Sites differ** in how slippery and how level the table is, where the camera hangs, light and colours, a worn or bent hand, and their products (shape, size, weight). A quarter of the sites is like the ones the robot learned from. A quarter only *looks* more different, a quarter only *acts* more different, and a quarter does both.
- **Two robots** do the same jobs:
  - **The planner** imagines 96 pushes with its world model and does the best one.
  - **The own program** learned from old recordings which push brings an object from here to there. It never uses the world model. The model only watches it, and says before each push where the object will end.
- **The world model** is a small JEPA. An eye turns the picture into 96 numbers, and a forecaster turns these numbers and a push into the numbers of the next picture. It also says how unsure it is. It learned from 108,225 pushes at 1,400 old sites. There are three copies with different random starts, and each site gets one of them. So does the own program.

What the person sees is only whether each job was done. When something falls, the robot is told and stops, and every record knows it. Everything else comes from the robot's own camera. To read the distance to the goal from a picture, all records use the same eye, the world model's. The own program's eye is about as good.

## The ways to give permission

Each way sees the same watched jobs and reads its own record. What a record is worth, each way has learned on 180 practice sites. All ways learn in the same way, with the same two learners, and each has one threshold that was set on the practice sites. Every way may also use the kind of job, and the same record from the other kinds of job at the site.

**Without a world model**
- **Always watch. Never watch.**
- **Two rules with one number:** alone after N good jobs in a row, or alone after N good jobs if not one of the first N failed. N was set in practice. "20 in a row" is reported too.
- **Counting:** how many watched jobs failed, and how many of them because something fell.
- **The simple record (the main rival):** counting, plus what the robot's camera saw after each push: how far from the goal the object was, how many pushes it took, whether it was there and then pushed away again, and how new the pictures look.
- **The record of a formula:** like the idea, but the predictions come from one line: the object moves as far as the paddle pushes it. Its record holds the same things as the idea's: how far off, in which direction, how close to the goal it expected the object, and how often its "now it is done" came true. It is added to counting and to the simple record. It shows whether a world model is needed.
- **A ruler:** the person also measures how far from the goal the object really ended. It is added to the simple record with the formula. This is the best a good engineer could do with a few seconds more per job.

**With a world model**
- **The prediction record (the idea):** how far off the predictions were. In mm, against the model's own doubt, and in the model's own numbers. On average, at worst and at the last push. Whether they were off in one direction, whether the model had foreseen falls, and how often its "now it is done" came true. To know whether that came true, it needs the person's yes or no for each job, so the number of failures is in this record too. The record without the yes or no is reported beside it.
- **Everything:** the simple record and the prediction record together. Also with a ruler.

## Round 1: a robot starts at new sites

480 new sites with 8 kinds of job, 100 jobs in each cell, for each robot. That is 768,000 jobs. Each way watches until its record is good enough, and then leaves. If it never is, all 100 jobs are watched.

**The score** is what these 100 jobs cost, averaged over all cells and both robots. Three things are asked:
- **(a) Does the prediction record add something?** "Everything" has to be clearly cheaper than the simple record, and on average by at least half a watched job in 100. That is little: counting alone already saves about 30 jobs in 100.
- **(b) Does it take a world model?** "Everything" has to be clearly cheaper than the simple record with the formula. The same has to hold when both also have the ruler. Any clear gain is enough here.
- **(c) Is the prediction record enough, without the camera's other measurements?** This is the idea as it was written down. The prediction record has to be clearly cheaper than counting, and than counting with the formula.

**The answer:**
- **Holds:** a, b and c.
- **Only as an extra:** a and b, but not c.
- **Fails:** neither of the two above, and the test rules out a gain of half a job over the simple record or over the simple record with the formula. "Rules out" means that the whole interval is above minus half a job.
- **Can't tell:** anything else.

**Reported beside it,** with the same rule: a failure costs 10 or 100, with and without the person coming back, each robot, and the answer without each single kind of job. Also the three copies of the world model, the four groups of sites, and a table in which every way has to decide after exactly 1, 3, 5, 10, 20, 40 or 60 watched jobs.

## Round 2: harder and more realistic

### 2a. A new kind of job at a site that is known

Seven kinds of job at a site have 40 watched jobs each. The eighth is new. Does the site's prediction record help to let the robot go earlier? The same sites and the same rule, for the new kind, and a way may now decide before the first job. So this is no second independent test. It is reported beside round 1.

### 2b. A site changes, and nobody watches

In simulation. 336 more sites. In every cell where at least 27 of the first 30 jobs went well, the robot works alone. After 20 more jobs in each cell the site changes overnight: the floor gets slippery or sticky, the camera is bumped, the hand gets bent, the light changes, or the products are different ones. At one site in seven nothing changes. Some changes are too small to matter. After the change each cell has 40 more jobs, and a change that nobody noticed by then counts with the failures up to there.

Each way watches its own record over all cells of the site. What is normal in a cell is taken from its first 30 jobs. The records hold the same things as in round 1, but job by job, and without the person's yes or no, because nobody watches. Each way adds up how unusual it looks (a CUSUM) and calls a person when the sum gets too high. What counts as unusual, and how high is too high, was set on 168 practice sites, so that there is at most one false alarm in 500 jobs.

**The score:** unwatched failures between the change and the alarm, for changes that lower the robot's success by 10 points or more.

**Does the prediction record help to notice a change sooner?** Yes: "everything" has clearly fewer unwatched failures than the simple record, on average at least 10% fewer, and clearly fewer than the simple record with the formula. This has to hold with the limits from practice, and also when the limits are set so that all records have the same false alarms on the new sites. No: with the limits from practice, a gain of 10% over the simple record is ruled out, or the formula does at least as well on average. Else: can't tell.

Also reported: only asking whether the robot sees the object at the goal, the prediction record alone, never calling anybody, and each kind of change.

### 2c. Real scoops

[UIUC Scooping](https://huggingface.co/datasets/pthangeda/scooping-dataset): a real arm made 6,700 scoops in 67 trays of sand, gravel, corn, paper balls and other ground. A tray is a place. Four kinds of scoop (shallow or deep, soft or stiff) are the tasks. A scoop is good if at least 10 cm3 come up.

A small model looks at the depth picture before the scoop and says how much will come up. For each tray it learned from the other trays, but not from one with the same materials. So it has seen each material somewhere, but not this place. What a record is worth is learned in the same way, from the other trays. So other test trays are used for learning, but never the tray itself. After 3, 5 or 10 watched scoops each way decides whether the arm may go on alone for the rest of that kind of scoop. It may if the chance of a failure is below 1 in 5, because a failure costs 5 watched scoops here. Only few cells go well more often than that. The simple record holds the failures and how much came up. The prediction record holds how far off the model was, in which direction, and what it had said.

Trays 1 to 20 had been looked at before. Trays 21 to 67 are the test.

**Do real scoops agree?** Each way is judged by its cost for each later scoop, after 5 watched ones. The trays are drawn again for the interval.
- **They support the idea** if "everything" is clearly cheaper than the simple record, and on average by at least 0.01 per scoop. In practice the simple record already saves about 0.11, and perfect knowledge would save about 0.06 more.
- **They contradict it** if the prediction record is clearly more expensive than counting, and "everything" isn't clearly cheaper than the simple record.
- **Else:** no clear difference.

This part is weak evidence either way. Its model is no JEPA, and it predicts badly.

## The verdict

`code/round.py verdict` applies one rule to three cases that are named now:
- **A. The usual case:** a failure costs 30, and the person comes back after 2.
- **B. Expensive failures that nobody notices:** a failure costs 100, and permission is for good.
- **C. As an alarm after a change** (round 2b).

| Verdict | When | What it means for a founder |
|---|---|---|
| **Holds** | A "holds", and the real scoops don't contradict | Let the prediction record decide when the person may leave |
| **Fails** | A "fails", B is neither "holds" nor "only as an extra", and C isn't "yes" | Don't build it. Count the failures and measure the miss |
| **Mixed** | anything else | It is only worth it in the cases that are named in the verdict line, or the test can't tell |

The verdict line always names the answers to A, B and C and the size of the gain in watched jobs.

## What I expect

Written before any test site existed. "Practice" are the 180 practice sites, or 168 for the alarm. "My guess" allows for practice being luckier than the test.

| Case | In practice | My guess for the test |
|---|---|---|
| **A. The usual case** | "Everything" is 0.4 watched jobs in 100 cheaper than the simple record [0.1, 0.6], and no cheaper than the simple record with the formula (0.1 dearer [-0.1, +0.4]) | Fails (95%) |
| **B. Expensive failures that nobody notices** | 1.6 cheaper than the simple record [0.4, 2.8], and 1.7 cheaper than with the formula [0.5, 2.9] | Holds (60%), only as an extra (10%), can't tell or fails (30%) |
| **C. As an alarm after a change** | "Everything" lets 1.75 failures happen before it calls, the simple record 1.78, the simple record with the formula 1.71. Never calling: 64. Against the simple record: 1% fewer [13% fewer, 12% more] | No (70%), can't tell (28%) |
| **Real scoops** (trays 1 to 20) | All records cost about the same: counting 0.893, the simple record 0.890, the prediction record 0.890, everything 0.892. The model is right in 63%, a guess in 60% | No clear difference (85%) |

So I expect **mixed**: not worth it in the usual case, perhaps worth it where failures are very expensive and nobody notices them.

## How this plan came about

- **The world was changed once, after a first look.** In the first version sites hardly differed, and the kind of job decided nearly everything. So sites now differ more, half of them in how they look and half in how they act.
- **The idea got a fuller record after the first practice run.** With 54 sites it did worse than counting. I added the last push, the direction of the errors, foreseen falls, and how far from the goal the model expected the object. With 180 sites it was then a little better than counting (-8% waste [-25, +12]).
- **A forecast for the single job was tried** (may the robot do *this* job alone?). It added almost nothing once the record was known, so permission is given cell by cell.
- **Two controls were added in practice:** the record of a one-line formula, and a person with a ruler.
- **Five AI checkers looked for loopholes before the freeze.** Four searched and a fifth tried to refute them. What changed because of them, all before any test site existed:
  - The camera hardly ever noticed a fall (11% of them). That had made the main rival weaker and the idea look better. Now every record knows about falls.
  - The simple record also gets the distance after each push.
  - The prediction record also learns how often the model's "now it is done" came true. That made it better.
  - The person comes back after a few failures. Before, permission was for good in every case. This makes the idea's gain smaller, and the result less a matter of luck.
  - Everything is counted in watched jobs. Before, it was in % of the cost above "perfect knowledge", which made small gains look large.
  - The old verdict rule would have said "mixed" in about 90% of the cases, even if the one-line formula did as well. Now the formula has to be beaten.
  - The alarm has to beat the formula too. The mark there went from 20% to 10%, because practice sat right on it.
- **Two more AI checkers compared the plan with the code and recomputed it, right before the freeze.** Nothing was wrong with the cost, the intervals or the alarm, and no way could see a later job. But counting didn't know about falls, and in round 2b the main rival lacked what the camera saw after each push. Both had helped the idea, and both are fixed. In round 2b the prediction record now also holds the last push, the direction of the errors and the foreseen falls. In practice the idea then looked good where failures are expensive, so the one-line formula got a full record too: before, it lacked the direction of its errors and its own "now it is done". The rules in this plan were worded more exactly.
- **The overnight changes were made stronger,** because only one in ten did any harm at first.
- **On the real scoops the model first learned only from trays without a shared material.** It was no better than a guess (right in 54%, against 60% for always saying "good"). So now it may have seen the materials elsewhere.
- The costs 10, 30 and 100 and the main cost of 30 were set after the very first look and before the practice runs that decide the settings. In practice the idea looks better when failures are more expensive.

## Settings

| Part | Setting |
|---|---|
| World model | Eye: 4 picture layers, 96 numbers out. Forecaster: 3 blocks with 384 numbers. 8,000 steps with 128 pushes each, step size 0.0015 |
| Own program | The same kind of eye, 2 layers. 6,000 steps with 128 pushes each |
| Old recordings | 108,225 pushes with random aim at 1,400 sites |
| What a record is worth | Two learners, mixed 30 to 70: logistic regression, and 300 small decision trees. Apart for each robot and each number of watched jobs. They learn the chance that a later job fails |
| The threshold of each way | A way lets go when this chance is below c / cost. c is picked from 15 values between 0.1 and 2.2, on practice sites, for each cost. On the real scoops c is 1 |
| Perfect knowledge (only for the table) | The failure rate of a cell as its 99 other jobs show it |
| Overnight changes | CUSUM with a score from logistic regression. Its two numbers were picked on practice |
| Real scoops | A small picture network, 1,200 steps with 64 scoops each, three copies averaged. Logistic regression for the records. 20 random orders of the scoops |


## Limits known before the start

- It is one simulated table with short pushes and small models.
- **Nobody is hurt here.** A rare, terrible failure can't be seen in 100 jobs, by any way.
- The sites come from the same source as the practice sites. A robot maker's next customers may be stranger than the last ones.
- What a record is worth is learned on 180 practice sites, where every job was watched. A start-up's first customers don't have that.
- The cells of one site are not independent, so the sites are drawn again and not the cells. What was learned in practice is not drawn again.
- In no cell with a wall does the robot ever do well enough to work alone. So these cells make every gain and loss about an eighth smaller, which matters for the mark of half a job. The answer without them is reported.
- The records from the other kinds of job at a site assume that somebody keeps writing down how those jobs went.
- The three copies of the world model are the same in practice and test.
- The record of the formula holds all the numbers of the model's record that a formula can have. It has no doubt, foresees no falls and has no numbers for a picture.
- The real scoops have no robot program, no picture afterwards and no JEPA model. All trays were in one lab.

## Changes after this was frozen

None yet. Each one is logged with the time and the reason. A run that dies is started again with the same code and the same random numbers. Finished sites are kept.
