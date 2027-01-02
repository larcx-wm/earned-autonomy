# What was found: Earned autonomy

## Update, 2 January 2027: searched again before the test

Six AI agents searched and a seventh tried to prove them wrong. arxiv.org, patent sites and most publishers can't be opened from here. So papers were read as text copies on huggingface.co, as project pages or code, or only as search summaries. The last column says which. Check a source before you quote it.

**Has anyone done it? Only in parts.** We found no study that gives two records the same number of watched runs per task and place, and then asks which one tells better where a robot may work alone: how often the world model's predictions came true, or how often the job was done. About 20 searches looked for one. That is not proof that nobody has done it.

**What is not new**
- **A record per place that decides "alone or with a person".** Oxford did it in 2016 for a car and its pedestrian detector.
- **Counting trouble per road segment and widening the area when the count is low enough.** That is in self-driving patents filed in 2019.
- **Leaving automatic mode when predictions miss.** Insulin pump patents describe it: the pump can hand back to the person when forecast and sensor differ too much.
- **A standing record of a world model's hits by condition and region.** DreamLedger (August 2026) has one. But it tells the planner which predictions to use, not the person when to leave.

| Work | What it did | What it leaves open | How it was read |
|---|---|---|---|
| [DreamLedger](https://arxiv.org/abs/2608.23863) (2026) | Logs each world-model prediction, checks it later, keeps credit per condition, region and look-ahead. It also tried plain counting of correct predictions. With 3 to 10 warm-up episodes counting refused far more often (63-67 against 47-48 per episode) | Steers the planner, not the person. Doesn't count finished tasks | Search summary of version 4 |
| [Fit for Purpose?](https://ori.ox.ac.uk/media/5704/2016iser_gurau.pdf) and [Learn from Experience](https://journals.sagepub.com/doi/abs/10.1177/0278364917730603) (2016, 2018) | Keeps a record per place, then drives alone or hands over to a person. 60 km of city driving. Adding how the place looks gave fewer wrong decisions | A pedestrian detector, not a world model | Search summary |
| [CPIP](https://arxiv.org/abs/2109.13974) (2022) | A learned error signal beat counting failures per map edge: over 80% fewer navigation failures | Chooses routes, not supervision. Unclear how careful the counting rival was | Search summary |
| [Competence-aware systems](https://arxiv.org/abs/2003.07745) (2020) | A robot learns from human feedback how much it may do alone in each situation | No learned world model, no prediction record | Search summary |
| [ET-GOA](https://www.frontiersin.org/articles/10.3389/frobt.2023.1294533) (2024) | Scores how unexpected things are for the robot's own model, then judges its chances again and tells a person | Moment by moment, no lasting record per place | Search summary |
| [Meta-assessment](https://ieeexplore.ieee.org/document/10255126/) (2023) | A second check predicts whether the robot's own success forecast is right | No permission per place, no test against counting seen | Search summary |
| [Sirius-Fleet](https://arxiv.org/abs/2410.22689) (2024) | A visual world model decides when a robot calls a person, and calls less as the robots improve | Moment by moment, no standing permission | Search summary |
| [Insulin pump patents](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10130767) | The pump can leave automatic mode when forecast and sensor differ too much | Not a robot, no lasting record | Search summary |
| [Self-driving patents](https://patents.google.com/patent/US11953333B2/en) (filed 2019) | Count expected bad events per mile for each road segment. A region that is good enough joins the allowed area | Counting, no world model. No test result seen | Search summary |
| [ARC (Wybe)](https://arxiv.org/abs/2609.12932) (2026) | Proposes 400 watched hours and at most 0.25 interventions per 100 hours, per task and site | A proposal without a test. One intervention in 400 hours only proves fewer than 1.19 per 100 hours (our arithmetic) | Notes of 28 December |
| [TwinTrial](https://huggingface.co/papers/2612.26425) (2026) | Set world-model verdicts beside 419 real robot runs. One model ranked the programs perfectly and still got 46% of the verdicts wrong | One place. No record per place | Parts of the text |
| [LeWorldModel re-run](https://huggingface.co/papers/2608.10145) (2026) | Better one-step prediction went with success on near goals (78, 84, 94%), but not on far goals (54, 12, 20%) | Three model versions in one simulated world | Parts of the text |
| [PhAIL](https://huggingface.co/papers/2612.16633) (2026) | Counting that shares knowledge between programs, tasks and set-ups, on 3,788 real runs. Sharing cut the error from 3.71 to 3.35 points in simulation | One lab, no world model, no permission | Parts of the text |

**What statistics says** (our arithmetic)
- **Counting one place alone is slow.** 20 good runs in a row prove only 86% success (95% sure). A claim of 95% needs 59 in a row. A robot that is right 90% of the time passes "20 in a row" 12% of the time at the first try.
- **Counting that shares knowledge between places is much faster.** If places like this one usually reach 95%, then 20 good runs make 90% success about 97% likely.
- **A measured miss says more than pass or fail.** If misses follow a smooth curve, one measured run is worth about two counted ones. If failures are sudden slips, it isn't worth more.
- **So expect little from 20 watched runs on.** A gain is most likely with few watched runs, for a new task in a known place, and when a place changes.

**The trap.** If a robot plans with its world model, the last prediction error is nearly the same as the distance by which it missed the goal. Then a ruler does the same job as a world model. A fair test needs the measured miss as a rival, and also a robot that doesn't plan with the model.

**Real recordings that fit**
- [UIUC Scooping](https://huggingface.co/datasets/pthangeda/scooping-dataset) (CC-BY-4.0): a real arm made 6,700 scoops in 67 trays of sand, gravel and other ground, with a depth picture before and the measured amount after. Trays can stand for places.
- [RoboArena](https://huggingface.co/datasets/RoboArena/DataDump_07-17-2026) (MIT) has about 17 sites, but only about 11% of its runs succeed. So no place would earn permission.
- [TwinTrial](https://huggingface.co/datasets/Robbyant-Research/TwinTrial-Franka419) (CC-BY-4.0) has world-model verdicts beside real runs, but only 21 pairs of task and program, all in one place.

**Corrections to what stands below**
- DreamLedger is near, not the same.
- "Only in papers" is too narrow: parts of the idea are in patents for cars and insulin pumps.

## First search, 28 December 2026

From the sweep on 28 December 2026. AI agents did the searching, and nobody was interviewed. Check a source before you quote it.

**Score:** 2 out of 5. **Has anyone done it?** Only in papers.

## Signs anyone wants it
There is indirect evidence for staged autonomy, none for basing it on world-model predictions. Wybe wrote its own per-task, per-site framework (https://wybe.me/). A November 2026 trade opinion piece advises sites to review regularly which exceptions a robot may handle alone (https://roboticsandautomationnews.com/2026/11/09/opinion-supervised-autonomy-in-robotics-starts-with-the-robots-worst-day/106840/). A review found no customer had published an independently audited intervention rate for any humanoid program (https://orionfive.ai/insights/humanoid-robots-in-production-2024-2026).

## Who might pay
Possibly robot fleet operators who want to cut supervision, or site safety managers and insurers who need a written reason to do so. No named buyer was found.

## What the second check changed
I changed the status from company_next_door to papers_only. Wybe is a real robot company, but its earned-autonomy levels are a published framework that its own summary calls a testable proposal, and its monitoring tool is listed as in progress. Nothing on its site says customers can buy the scheme or that its deployed robots are governed by it. DreamLedger was marked 'same' but is only near: when the record is poor, the robot looks again, creeps forward or plans a shorter step. It does not call a person or change how much supervision the robot gets. Searches for insurers, safety-testing firms and fleet platforms found neighbours such as Koop and SafeWorld, but none that grants or removes autonomy from a prediction record. The promise stays at 2: counting real successes and human interventions is simpler and closer to what a safety manager needs.

## Closest matches
- [ARC-2: Continuous Compliance Through Delta Management (Wybe)](https://arxiv.org/abs/2611.21811) (paper, near): Proposes measuring all the time how far a robot has drifted from the state it was approved in, and withdrawing permission in stages; the abstract does not mention world models or report a deployment.
- [Wybe research page](https://wybe.me/) (company, near): Lists its Levels of Earned Autonomy as a published framework and its on-site monitoring tool as in progress, while separately offering robots that call a pilot when unsure.
- [SafeWorld](https://safeworld.ai) (company, loose): Sells simulated safety testing for robots working around people, meant to guide deployment decisions; its page does not mention world models or a record of past predictions.
- [Koop](https://www.koop.ai/industry/robotics-av) (company, loose): Sells security and quality certification help and insurance to robot and self-driving companies; nothing seen on the page sets how much a robot may do alone.
- [DreamLedger: Where to Refuse World-Model Imagination Using Execution-Settled Credit](https://arxiv.org/abs/2608.23863) (paper, same): Logs every prediction the planner uses, checks it against what happened, builds credit by operating condition, region and how far ahead it looked, and refuses to rely on predictions where credit is low; shown on a real Franka arm, with adapters tested for DreamerV3, TD-MPC2 and V-JEPA 2-AC.
- [Wybe: Levels of Earned Autonomy (LEA) and ARC](https://wybe.me/) (company, near): A robot company whose published framework grants autonomy in levels per task and per site, starting with a human pilot and earned through documented work; its live monitoring tool, ARC Monitor, is listed as in progress.
- [ARC: Autonomous Robotics Compliance](https://arxiv.org/abs/2609.12932) (paper, near): Wybe's preprint proposes example thresholds such as 400 supervised hours and at most 0.25 interventions per 100 hours, with an automatic drop of one level when conditions fail; it calls itself a proposal, not an established system, and its text never mentions world models.
- [Learning to Optimize Autonomy in Competence-Aware Systems](https://arxiv.org/abs/2003.07745) (paper, near): A robot learns from experience and human feedback how much it may do alone in each situation, weighing the cost of human help; tested on robot delivery and driving problems, without a learned world model.
- [Task-Oriented Active Learning of Model Preconditions for Inaccurate Dynamics Models](https://arxiv.org/abs/2401.04007) (paper, near): Learns from real trials where a robot's prediction model is accurate and restricts planning to those regions, including a real plant-watering task.

## Turned out not to match
- DreamLedger is 'near', not 'same': it decides whether the planner may rely on a prediction and otherwise uses an automatic fallback, not whether the robot may work without a person. Its real-robot part shows the record-keeping and one refusal, and the authors say grasping would need new success checks.
- Wybe does not support the status company_next_door: its scheme is a published proposal, not something shown to be sold or in use.

## LLM companies it came from
Plover Labs, Sycamore, Evos, ankerkern
