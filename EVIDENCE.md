# What was found: Earned autonomy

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
