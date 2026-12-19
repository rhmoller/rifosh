# Code quality metrics for long-term maintainability (2026-12-05)

A literature and tool survey, with no measurements on rifosh. The question: can a "vibe" sense
of good or bad code be turned into metrics that strongly predict quality, so they can
deterministically steer how the project evolves? The focus is long-term maintainability.

Short answer: no single static metric strongly predicts it. Decades of research agree on this.
What predicts it well is a few code-level metrics, signals from the **change history**, and,
best of all, directly measuring **how expensive changes actually are**. The practical way to
steer a project with these is a ratchet ("never get worse"), not fixed thresholds.

Method: what I remembered of the literature, checked against three web searches on
2026-12-05. Classic papers are cited from memory (author, venue, year). Treat the specific
numbers below as what the papers report. They were not re-derived here.

## What the research says, strongest evidence first

**1. Size explains most of what metrics "predict."** El Emam, Benlarbi, Goel, Rai, "The
confounding effect of class size on the validity of object-oriented metrics" (TSE 2001): many
OO metrics lose their predictive power once lines of code are controlled for. Treat any metric
that tracks size with suspicion. The classic **Maintainability Index** (Oman & Hagemeister
1992) is mostly LOC plus Halstead measures in a formula fitted to a handful of 1990s systems.
The SIG group (Heitlager, Kuipers, Visser, "A practical model for measuring maintainability",
QUATIC 2007) criticised it for exactly this and built a replacement.

**2. History metrics beat code metrics.** This is the most robust result in the field.
- Rahman & Devanbu, "How, and why, process metrics are better" (ICSE 2013): churn, number of
  developers and change history predict defects better than static code metrics, and they hold
  up better over time.
- Nagappan & Ball (ICSE 2005): *relative* code churn predicts defect density.
- Nagappan, Murphy, Basili (ICSE 2008): on Windows Vista, metrics about the organisation (who
  touches what) predicted failure-proneness better than any code metric.
- Bird et al., "Don't touch my code!" (FSE 2011): low ownership and many minor contributors
  correlate with defects.
- D'Ambros, Lanza, Robbes (WCRE 2009): **change coupling** (files that always change together)
  correlates with defects. It is also the best way to detect hidden architectural coupling.

**3. Architecture-level metrics** come from the Kazman, Cai and MacCormack line of work.
- *Propagation cost* (MacCormack, Rusnak, Baldwin, Management Science 2006): how much of the
  system a change can reach, through the transitive dependency closure.
- *Decoupling Level* (Mo, Cai, Kazman et al., ICSE 2016): designed to measure maintenance
  complexity at the architecture level.
- *Design Rule Spaces / architecture hotspots* (Xiao, Cai, Kazman FSE 2014; Mo et al. WICSA
  2015): most of the bug-prone and change-prone files cluster in a few flawed structures, such
  as unstable interfaces, modularity violations and cyclic dependencies. Fixing the structure
  fixes the cluster.

**4. Code smells: mixed evidence.** Khomh et al. (EMSE 2012) and Palomba et al. (2018) found
smelly classes more change-prone and fault-prone. However, Sjøberg et al., "Quantifying the
effect of code smells on maintenance effort" (TSE 2013), measured actual maintenance effort in
a controlled setting, and the smell effects largely disappeared once file size and number of
changes were controlled for. Smells are a symptom of being large and touched often, not an
independent cause.

**5. Function-level complexity has a modest effect.** A meta-analysis of about 24k human
evaluations (Muñoz Barón, Wyrich, Wagner) found that SonarSource's Cognitive Complexity
correlates with comprehension time and rated understandability. It does not reliably predict
whether people understand the code *correctly*. Cyclomatic complexity does worse. Lavazza et
al. find a small gain from adding it to understandability models. These metrics are useful as
a cap on extremes, not as a gradient to optimise.

**6. Composite "Code Health" (CodeScene)** has the most outcome-linked numbers, but they come
from the vendor.
- "Code Red" (39 proprietary codebases, about 30.7k files): low-health code has 15× more
  defects, and resolving issues in it takes 124% longer.
- A 2024 follow-up on the same data: the effect is nonlinear, with most of the variation at the
  unhealthy end.
- A Jan 2026 peer-reviewed study, known only from the vendor's press release: AI assistants
  raise defect risk about 30% in unhealthy code, and the "break rate" rises steeply below a
  Code Health of 7.0.
- An Oct 2026 pre-registered study tests whether Code Health predicts the **token cost** of
  agent code review on 465 agent-authored PRs. That is directly relevant if agents do much of
  the development.
- Independent replication is still thin.

**7. Tests: coverage is weak, mutation score is better.** Inozemtseva & Holmes, "Coverage is
not strongly correlated with test suite effectiveness" (ICSE 2014): the correlation goes once
suite size is controlled for. Google's mutation-testing papers (Petrović & Ivanković
ICSE-SEIP 2018; Petrović et al. 2021) show that mutation feedback during review changes
developer behaviour.

**8. AI-era evidence is unsettled.**
- A human study (EMSE 2026, data from late 2024) found no maintainability penalty when other
  developers evolved AI-co-developed code.
- An MSR 2026 study of 403 agent "readability" commits reportedly made the Maintainability
  Index worse in 56% of them and cyclomatic complexity worse in 43%. I only saw this secondhand
  (DZone) and did not verify it against the paper.
- GitClear-style reports show rising churn and copy-paste.
- Molison et al. (2025, earlier models, SonarQube on coding tasks) found LLM code had fewer bugs.
- If an agent can see a metric, it will optimise it, so Goodhart's law applies fully.

## Tools

| Purpose | Tools (C-friendly ones marked ✱) |
|---|---|
| Function metrics | **Lizard ✱** (CCN, length, params, many languages), **clang-tidy `readability-function-cognitive-complexity` / `readability-function-size` ✱**, pmccabe ✱, SonarQube |
| History / hotspots / change coupling | **code-maat ✱** (free, from Tornhill's *Your Code as a Crime Scene*), CodeScene (commercial; Code Health, hotspots, has a CLI), PyDriller (build your own), Hercules |
| Architecture | DV8 (Cai/Kazman, DRSpaces, Decoupling Level), SciTools Understand, include-graph scripts ✱ (cycle and layering checks) |
| Duplication | PMD-CPD ✱, jscpd ✱ |
| Test strength | **Mull ✱** (LLVM mutation testing), llvm-cov/gcov ✱ |
| Composite models | SIG/TÜViT maintainability model (ISO 25010-based), SonarQube SQALE debt ratio |

Whether Mull and the clang-tidy checks work with the HIP sources (`src/kernels/*.hip`) has not
been tried. They may only cover the host C.

## How to use this for deterministic control

1. **Gate on low-noise invariants, enforced as a ratchet.** Set hard caps on function cognitive
   complexity, function length, nesting depth, parameter count and file size. Forbid include
   cycles and layering violations. Cap duplication. Store a baseline and fail CI only if a
   *changed* function or file gets worse. Ratchets avoid the "fix 400 legacy warnings first"
   trap and give an agent clear, deterministic feedback.
2. **Track history metrics without gating on them.** Watch hotspots (complexity × change
   frequency), change coupling across module boundaries that should be independent, and rework
   rate (code rewritten within about 3 weeks of being written). These are the strongest signals,
   but they lag and are noisy per commit, so use them to pick refactoring targets rather than to
   block merges.
3. **Measure the outcome itself.** Maintainability is the cost of change. Ousterhout's "change
   amplification" (*A Philosophy of Software Design*) is the operational form: how many files
   and lines a conceptually small change has to touch. With agents this can be measured
   directly. Keep a fixed set of realistic change requests (add a model variant, add an op,
   change an API field), have an agent run them periodically against a snapshot, and record
   success rate, turns and tokens, and diff size. If that number creeps up, the code is getting
   harder to maintain, whatever the static metrics say. This is the closest thing to a metric
   that "strongly indicates" maintainability. (guess: noisy run to run; would need several runs
   per task and a pinned model.)
4. **Calibrate against our own judgment.** Record pairwise "A is better than B" judgments on
   real code from this repo; pairwise comparisons are much more reliable than absolute ratings.
   Then check which metrics agree with them. That gives a metric validated on *this* codebase
   instead of borrowed thresholds.
5. **Pair metrics that pull in opposite directions** to resist gaming. A complexity cap alone
   pushes agents to split functions mechanically. Add a check on fan-out, indirection depth or
   change amplification so the cheap way to game one metric shows up in another.

Bottom line: static metrics are good for catching extremes. History metrics are good at
locating where maintainability is going wrong. Only measuring change cost directly tells
whether the project is actually getting harder to evolve.

## Open questions and next steps

- Run Lizard and the clang-tidy size/complexity checks over `src/` to get a baseline. Do they
  handle `.hip` files?
- Run code-maat over the git log: hotspots and change coupling. Do the coupled pairs match what
  the module boundaries intend?
- Build a ratchet: store per-function metrics, fail only on changed functions that got worse.
- Draft 5–10 benchmark change requests for the change-cost measurement, and decide how many
  runs per task make the number stable.
- Read the primary papers behind the 2026 claims (CodeScene AI break rate, MSR 2026 agent
  readability study) before relying on their numbers.

*Since:* Lizard and the hotspot and change-coupling counts were run once, kernels included
([Qwen4](2026-12-05-qwen4.md), "structure after the speed work"). Mull is not packaged for
this machine; `tools/mutate.py` does its job for host C ([checks](2026-12-07-checks.md)). The
ratchet, the change requests and the papers are open ([backlog](backlog.md)).

*Since (2026-12-15):* the ratchet on per-function metrics is decided against, and has left
the backlog. Lizard on 2026-12-14 (`lizard src -l c -l cpp`, `main` at 9c5fc1f; 890 functions
of host C and the kernels' headers, the `.hip` files not read): the median function is 13
lines, the 90th percentile 36, the longest 94 (`experts_tile`); the largest cyclomatic
complexity is 30 (`rf_qwen4_forward_draft`). With lengths like these a ratchet would catch
little, and it would invite splitting a function to pass it (point 5 above). The change
requests, the pairwise judgments and the papers stay open.

## Sources

- [Code Red: The Business Impact of Code Quality](https://ar5iv.labs.arxiv.org/html/2203.04374)
- [Increasing, not Diminishing: Investigating the Returns of Highly Maintainable Code](https://arxiv.org/abs/2401.13407)
- [CodeHealth Predicts the Token Cost of Agentic Code Review (pre-registered, 465 agent PRs)](https://arxiv.org/pdf/2610.21914)
- [Technical Debt Friction for Maintenance Prioritization: An Industrial Multi-Case Study](https://arxiv.org/pdf/2607.01850)
- [AI Coding Assistants Increase Defect Risk by 30% in Unhealthy Code (CodeScene press release)](https://tools.prnewswire.com/en-us/live/20823/release/20260128EN71904)
- [An Empirical Validation of Cognitive Complexity as a Measure of Source Code Understandability](https://arxiv.org/abs/2007.12520)
- [Cognitive complexity and understandability (Lavazza et al.)](https://arxiv.org/html/2303.07722v2)
- [AI-assisted code maintainability, human study (EMSE 2026)](https://link.springer.com/article/10.1007/s10664-026-10889-1)
- [Code-level and commit-level metrics of AI-generated code (arXiv 2603.27130)](https://arxiv.org/html/2603.27130v2)
- [Is LLM-Generated Code More Maintainable & Reliable than Human-Written Code?](https://arxiv.org/abs/2508.00700)
- [AI broke code quality (DZone, secondary source)](https://dzone.com/articles/ai-broke-code-quality)
