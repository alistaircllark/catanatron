# Training Recipes of Superhuman / Top-Human Game AIs (Imperfect Info, Stochastic, Multi-player) — Reference for a Catan Bot

Notes compiled 2026-11-24. Legend: numbers marked **[verified]** were read in the primary paper text this session; numbers marked **[not re-verified]** come from prior knowledge of the papers and should be checked before being quoted in a final report (they are repeated in Gaps).

## Q1. What was the recipe for each system (IL pretraining, self-play RL, league, CFR/search, PBT, reward shaping)?

### Takeaway
There are three families of recipe. (a) **Human-data IL then self-play RL**, with human data regularizing exploration: AlphaStar, Suphx, Cicero, Honor of Kings. (b) **Pure self-play RL from scratch** with heavy engineering: OpenAI Five, DeepNash, AlphaZero/MuZero. (c) **Self-play plus game-theoretic search** (CFR-style): Pluribus, ReBeL, Student of Games, and Cicero's piKL planner. For a stochastic 3–4 player game with hidden cards and trading, the most relevant precedents are Suphx (4-player, stochastic, hidden tiles), Pluribus (6-player, no Nash guarantees, cheap compute) and Cicero (negotiation).

### Cited Findings
**AlphaStar (DeepMind, StarCraft II; Nature, Oct 2019)**
- Supervised imitation learning on human replays produced an initial policy "better than 84% of active players". League training then starts only from these SL agents, and distillation toward human statistics biases exploration toward human strategies during self-play — [DeepMind blog](https://deepmind.google/discover/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/)
- The league has three roles. Main agents train against all past players and themselves, main exploiters train against the main agents, and league exploiters train against all past players. The configuration was 3 main agents, 3 main exploiters and 6 league exploiters (one or two per race) — [DeepMind blog](https://deepmind.google/discover/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/)
- Result: Grandmaster with all 3 races, above 99.8% of ranked Battle.net players — [DeepMind blog](https://deepmind.google/research/breakthroughs/alphastar/)

**OpenAI Five (Dota 2; arXiv 1912.06680, Dec 2019)**
- Pure self-play PPO, no human data. The network is a single-layer 4096-unit LSTM, which is 84% of a model with more than 150M parameters, and the same weights are replicated across the 5 heroes **[verified]** — [OpenAI Five paper](https://arxiv.org/abs/1912.06680)
- Reward shaping: the reward includes deaths, resource collection, etc., and is "symmetrized" by subtracting the opposing team's reward to keep the game zero-sum. The reward function was designed once at the start and rarely changed **[verified]** — [paper §, App. G](https://arxiv.org/abs/1912.06680)
- **"Surgery"** lets the model keep training across environment and architecture changes without restarting. There were about 20 or more surgeries over 10 months, roughly one every 1–2 weeks **[verified]** — [paper](https://arxiv.org/abs/1912.06680)
- The game was restricted to 17 of 117 heroes **[verified]** — [paper](https://arxiv.org/abs/1912.06680)
- Results: beat world champion OG on 13 Apr 2019 and won 99.4% of more than 7,000 public games **[verified]** — [paper](https://arxiv.org/abs/1912.06680)

**Pluribus (CMU/Facebook, 6-player no-limit hold'em; Science, Jul 2019)**
- A "blueprint" strategy was computed offline by self-play with a Monte Carlo CFR variant. At play time it runs depth-limited real-time search. No human data was used — [CMU news](https://www.cmu.edu/news/stories/archives/2019/july/cmu-facebook-ai-beats-poker-pros.html); [Scientific American](https://www.scientificamerican.com/article/ai-conquers-six-player-poker/)
- Evaluation: each pro played 5,000 hands against five copies of Pluribus — [CMU news](https://www.cmu.edu/news/stories/archives/2019/july/cmu-facebook-ai-beats-poker-pros.html)

**ReBeL (Facebook, 2020) and Student of Games (DeepMind; Science Advances 9, eadg3256, 2023)**
- Student of Games combines self-play learning, search (growing-tree CFR, "GT-CFR") and game-theoretic reasoning. It is strong in chess, Go, heads-up no-limit hold'em and Scotland Yard, and it converges to perfect play as compute and capacity grow — [arXiv 2112.03178](https://arxiv.org/abs/2112.03178); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10651118/)
- ReBeL is the AlphaZero-like analogue for imperfect information. It runs self-play RL plus search over "public belief states", with CFR in subgames and a learned value net. It was shown for 2-player zero-sum (HUNL, Liar's Dice) **[not re-verified]** — [arXiv 2007.13544](https://arxiv.org/abs/2007.13544)

**DeepNash (DeepMind, Stratego; Science, Dec 2022; arXiv 2206.15378)**
- Model-free self-play RL with **no search**. The algorithm, R-NaD (Regularised Nash Dynamics), repeats three steps: a reward transformation that regularizes toward a reference policy, solving the resulting dynamics to a fixed point, and setting the reference policy to that fixed point. It converges to an approximate Nash equilibrium instead of cycling **[verified]** — [arXiv 2206.15378](https://arxiv.org/abs/2206.15378)
- Architecture: a U-Net torso with residual blocks, a value head and 3 policy heads (deployment, piece selection, move). Fine-tuning and test-time post-processing threshold and discretize low-probability actions **[verified]** — [paper](https://arxiv.org/abs/2206.15378)
- Results: win rate above 97% against all existing Stratego bots. Against Gravon humans it won 42 of 50 ranked matches (84%) in April 2022, placing 3rd on the yearly and all-time leaderboards **[verified]** — [paper](https://arxiv.org/abs/2206.15378)

**Cicero (Meta, Diplomacy; Science 378:1067, Dec 2022)**
- **Data:** 125,261 webDiplomacy games, of which 40,408 contained dialogue, with 12,901,662 messages **[verified]** — [Bakhtin et al. 2022 (author PDF)](https://noambrown.com/papers/22-Science-Diplomacy.pdf). Meta's blog says "over 40,000 human games" for the dialogue fine-tune, which is consistent with the 40,408 dialogue games — [Meta blog](https://ai.meta.com/blog/cicero-ai-negotiates-persuades-and-cooperates-with-people/)
- **Dialogue:** R2C2, a 2.7B-parameter Transformer pretrained on internet text and then fine-tuned. It is conditioned on **intents**, meaning planned actions for the sender and recipient. Intents were annotated on human data with an intent model, and at play time they come from the planner **[verified]** — [paper](https://noambrown.com/papers/22-Science-Diplomacy.pdf)
- **Strategy:** human-imitation anchor policies plus **piKL**, a KL-regularized planning method, and self-play RL "that penalized the agent for deviating too far from human behavior". Intents are recomputed during each negotiation period **[verified]** — [paper](https://noambrown.com/papers/22-Science-Diplomacy.pdf)
- **Filtering:** candidate messages pass through filters for nonsense, value and intent consistency, plus classifiers that separate human from model text — [Meta blog](https://ai.meta.com/blog/cicero-ai-negotiates-persuades-and-cooperates-with-people/)
- **Key negative result:** the authors report that a self-play algorithm that was superhuman in no-press 2-player Diplomacy did poorly with humans. Self-play without human data also produced "uninterpretable language" **[verified]** — [paper](https://noambrown.com/papers/22-Science-Diplomacy.pdf)
- **Results:** 40 anonymous league games over 72 hours, 5,277 messages sent, more than double the average human score, and top 10% of players with more than one game **[verified]** — [paper](https://noambrown.com/papers/22-Science-Diplomacy.pdf)

**Suphx (Microsoft Research Asia, 4-player Riichi Mahjong; arXiv 2003.13590, 2020)**
- **SL:** five deep CNNs (discard, Riichi, Chow, Pong, Kong) with no pooling, trained on Tenhou top-player data. Training sizes were discard 15M, Riichi 5M, Chow 10M, Pong 10M and Kong 4M state-action pairs. Discard test accuracy was 76.7% — [Suphx paper](https://ar5iv.labs.arxiv.org/html/2003.13590)
- **Self-play RL** (policy gradient) starts from SL, and three techniques are specific to stochastic, hidden-information, multi-player play:
  - **Global reward prediction.** A GRU predicts final game reward from round scores, and the per-round reward is Φ(x^k) − Φ(x^(k−1)). This solves credit assignment across 8–12 rounds — [paper](https://ar5iv.labs.arxiv.org/html/2003.13590)
  - **Oracle guiding.** A training-time agent sees opponents' hidden tiles and the wall. Those perfect features are dropped out gradually (γ from 1 to 0) until the agent uses only observable info, then training continues at learning rate ÷10 — [paper](https://ar5iv.labs.arxiv.org/html/2003.13590)
  - **pMCPA**, run-time Monte Carlo adaptation of the policy to the current private hand, using 100K simulated trajectories per round. It gave a 66% win rate over the non-adapted policy but was *not* used online because of time limits — [paper](https://ar5iv.labs.arxiv.org/html/2003.13590)
- Result: 10 dan record, 8.74 stable dan over 5,760 games, above 99.99% of ranked Tenhou players. Top humans reach 7.46 stable dan, and bots NAGA and Bakuuchi 6.64 and 6.59 — [paper](https://ar5iv.labs.arxiv.org/html/2003.13590)

**Honor of Kings / Tencent "Towards Playing Full MOBA Games" (NeurIPS 2020; mobile MOBA)**
- Curriculum self-play with off-policy adaptation, multi-head value estimation, **policy distillation** (teacher agents per lineup distilled into one student), and MCTS for drafting. It covers a 40+ hero pool, against OpenAI Five's 17 — [arXiv 2011.12692](https://arxiv.org/abs/2011.12692)
- Results: 95.2% win rate over 42 matches against professionals, and 97.7% over 642,047 matches against "High King" players — [arXiv 2011.12692](https://arxiv.org/abs/2011.12692); [NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/06d5ae105ea1bea4d800bc96491876e9-Abstract.html)

**AlphaZero / MuZero / Gumbel MuZero**
- Gumbel AlphaZero and Gumbel MuZero use Gumbel-top-k sampling without replacement plus sequential halving at the root. They match the state of the art on Go, chess and Atari, and are much better when planning with *few simulations* — [ICLR 2022 poster](https://iclr.cc/virtual/2022/poster/6418)
- Stochastic MuZero (Antonoglou et al., 2021/ICLR 2022) extends MuZero to stochastic environments with afterstates and chance codes, demonstrated on 2048 and backgammon — referenced in [EfficientZero V2](https://arxiv.org/html/2403.00564v2)

### Inferences
- Catan has dice (chance nodes), hidden dev cards and resource hands, 3–4 players, and trading. Each ingredient has a precedent:
  - Chance and hidden state: Suphx's oracle guiding (train a critic or teacher with full hand visibility, then distill) and Stochastic MuZero or explicit chance nodes in search.
  - Multi-player and delayed reward: Suphx's global reward predictor (VP-based potential shaping).
  - Opponent diversity: AlphaStar-style league or past-checkpoint pools, rather than pure latest-self self-play.
  - Trading/negotiation: Cicero's intent-conditioned messaging, plus piKL-style regularization toward a human or heuristic anchor so trade offers stay "human-compatible".
- Catanatron already has a fast simulator and strong heuristic bots, such as AlphaBeta and the repo's new bots. These can stand in for "human data" as the IL anchor and as fixed exploiter or evaluation opponents, the way AlphaStar's SL agents seeded its league.

### Gaps
- AlphaStar's exact compute: a secondary mirror says each agent used 32 TPUv3 for 44 days, but this was not confirmed against the Nature text.
- Honor of Kings hardware figures were not retrieved.
- ReBeL details are from memory and were not re-verified.

## Q2. Compute, number of games, training time

### Takeaway
Compute spans about six orders of magnitude. Pluribus needed about 12,400 CPU core-hours, roughly $150 of cloud compute. Suphx needed tens of GPUs for days. OpenAI Five and AlphaStar needed thousands of accelerators for months. DeepNash used about 1,000 TPU nodes. The cheap end of this range combines search, abstraction and strong priors with a fast simulator. The expensive end is model-free RL in real-time games.

### Cited Findings
| System | Compute | Games / experience | Wall-clock |
|---|---|---|---|
| OpenAI Five | 770±50 PFLOP/s-days of optimization compute at the OG match, 820±50 at shutdown. Up to 1,536 optimizer GPUs at peak. Optimizer GPUs were only about 30% of spend; rollout GPUs were another 30% and rollout CPUs another 30% **[verified]** | Batches of 1–3M timesteps, ~2M frames every 2 s | 180 days of training spread over 10 months (30 Jun 2018 – 22 Apr 2019) **[verified]** — [paper](https://arxiv.org/abs/1912.06680) |
| OpenAI Five "Rerun" | 150±5 PFLOP/s-days, about 20% of the original, using the final code with no surgery. It reached a 98% win rate against the final OpenAI Five **[verified]** | — | 2 months — [paper](https://arxiv.org/abs/1912.06680) |
| DeepNash | 768 TPU nodes for learners plus 256 TPU nodes for actors. Batch of 768 trajectories, 7.21M learner steps **[verified]** | Not stated as a game count | Not found — [paper](https://arxiv.org/abs/2206.15378) |
| Pluribus | 12,400 CPU core-hours on a 64-core server, no GPUs. Live play on 2 CPUs and 128 GB RAM | Self-play CFR | 8 days for the blueprint — [CMU](https://www.cmu.edu/news/stories/archives/2019/july/cmu-facebook-ai-beats-poker-pros.html); [TechCrunch](https://techcrunch.com/2019/07/11/ai-smokes-5-poker-champs-at-a-time-in-no-limit-holdem-with-ruthless-consistency) |
| Suphx | Each RL agent used 44 GPUs (4 Titan XP parameter servers and 40 K80 self-play workers). Evaluating 1M games used 20 K80s for 2 days | 1.5M self-play games per RL agent. The final Suphx equals about 2.5M games | 2 days per RL agent — [paper](https://ar5iv.labs.arxiv.org/html/2003.13590) |
| AlphaStar | 32 TPUv3 per agent for 44 days (secondary source, unconfirmed) | Not retrieved | 44 days — [UPenn mirror](https://www.seas.upenn.edu/~cis520/papers/RL_for_starcraft.pdf) |
| Cicero | A secondary write-up says 448 GPUs generated self-play data. DipLLM estimated Cicero's data needs from GPU usage because exact figures were never published | 125,261 human games for imitation | Not found — [DipLLM](https://arxiv.org/abs/2506.09655) |

### Inferences
- A Catan simulator in Python like Catanatron is far slower than poker or Mahjong engines. Suphx's 1.5–2.5M games is a realistic target scale for a 4-player stochastic game, and it is feasible on one workstation only with a fast (vectorized or compiled) engine, or with strong priors that cut the number of games needed.
- The OpenAI Five Rerun shows that clean code plus final hyperparameters cuts compute by about 5x relative to iterative development. Expect most of the budget in a hobby project to go to iteration, not to the final run.

### Gaps
- AlphaZero chess and Go numbers (5,000 first-gen TPUs for self-play, 44M chess games, 9 hours) were not re-verified this session — [arXiv 1712.01815](https://arxiv.org/abs/1712.01815)
- No reliable source was found for Cicero's total training compute or for AlphaStar's total games.

## Q3. Which methods handle multi-player general-sum games and negotiation?

### Takeaway
No method has Nash guarantees beyond 2-player zero-sum. Systems in multi-player settings rely on empirical robustness instead. Pluribus uses a CFR blueprint without guarantees but with strong empirical play. Suphx uses plain self-play RL. Cicero regularizes toward human play, because pure self-play equilibria do not cooperate well with humans. Cicero is the only system in this set that handles negotiation, and it does so by grounding language in planned actions (intents).

### Cited Findings
- In 2-player zero-sum games, self-play converges to a strategy that cannot lose in expectation. In games with cooperation, self-play without human data "is no longer guaranteed" to find a policy that works with humans, partly because of the many possible equilibria and the need to model what others will do **[verified]** — [Cicero paper](https://noambrown.com/papers/22-Science-Diplomacy.pdf)
- piKL: an iterative planner that predicts every player's policy and moves toward higher expected value while staying close (by KL divergence) to the human-imitation policy. It models humans better than SL alone — [Meta blog](https://ai.meta.com/blog/cicero-ai-negotiates-persuades-and-cooperates-with-people/)
- DeepNash's R-NaD and Student of Games' GT-CFR target 2-player zero-sum Nash equilibria. Their guarantees do not extend to 3 or more players — [DeepNash](https://arxiv.org/abs/2206.15378); [SoG](https://arxiv.org/abs/2112.03178)
- Pluribus is the main empirical evidence that CFR-style self-play works in 6-player poker despite the lack of theory — [Scientific American](https://www.scientificamerican.com/article/ai-conquers-six-player-poker/)
- Earlier Catan-specific work used deep RL on trading dialogue in Catan in 2015 — [arXiv 1511.08099](https://arxiv.org/abs/1511.08099)

### Inferences
- Catan trading is far narrower than Diplomacy dialogue. It reduces to structured offers (give X, receive Y) plus accept or reject. A Cicero-lite design is plausible: a trade "intent" comes from the planner's value estimate, and the "language" is the structured offer, so no LLM is needed. An LLM layer would matter only for natural-language play with humans.
- For multi-player self-play, sample a population of opponents (past checkpoints plus heuristic bots), as in AlphaStar's league. Otherwise the learned trading policy may only be exploitable or cooperative against copies of itself.

### Gaps
- No published superhuman Catan agent with trading was found, and no human-expert-level benchmark for one exists.

## Q4. Fast simulator vs. learning from human replays

### Takeaway
Every system used a simulator for RL. Human data was decisive where exploration is hard (AlphaStar, Suphx) or where human compatibility matters (Cicero). It was unnecessary where search or CFR can bootstrap from scratch (Pluribus, AlphaZero, DeepNash, OpenAI Five), at the price of more compute.

### Cited Findings
- AlphaStar's SL-only policy was already better than 84% of players, and human statistics guided its exploration — [DeepMind blog](https://deepmind.google/discover/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/)
- Suphx used 44M SL samples and then self-play RL — [paper](https://ar5iv.labs.arxiv.org/html/2003.13590)
- OpenAI Five reran the real Dota 2 game on CPUs for rollouts, which were about 30% of cost — [paper](https://arxiv.org/abs/1912.06680)
- DeepNash's actor loop was written in C++ with fibers on OpenSpiel interfaces for throughput — [paper](https://arxiv.org/abs/2206.15378)
- Pluribus used no human data, only self-play CFR — [CMU](https://www.cmu.edu/news/stories/archives/2019/july/cmu-facebook-ai-beats-poker-pros.html)

### Inferences
- Large public human-replay datasets for Catan are scarce; Colonist.io data is not openly released, as far as found. The practical substitute is IL from Catanatron's strongest heuristic or search bots, then RL. This "bootstrap from a search teacher" pattern mirrors AlphaZero's policy-target idea.
- Simulator throughput is likely the binding constraint. Engineering effort on a fast or batched engine pays off more than model architecture.

### Gaps
- Availability of human Catan game logs (Colonist.io, JSettlers) was not researched here.

## Q5. Recent (2024–2026) advances that make this cheaper

### Takeaway
Three trends make this cheaper: few-simulation search (Gumbel), open single-GPU AlphaZero/MuZero frameworks, and fine-tuned LLMs that approach the specialist-agent level with far less data (DipLLM, 2025). LLM-only agents that improve themselves still plateau on shallow heuristics in Catan (HexMachina, 2025).

### Cited Findings
- **MiniZero (2023–24):** an open-source framework implementing AlphaZero, MuZero, Gumbel AlphaZero and Gumbel MuZero. Gumbel Zero performs significantly even with **2 simulations**, and "progressive simulation" ramps up simulations at fixed total compute. Recommended hardware is a single GTX 1080 (8 GB) class GPU and 64 GB RAM — [arXiv 2310.11305](https://arxiv.org/html/2310.11305v3); [GitHub](https://www.github.com/rlglab/minizero)
- **EfficientZero V2 (2024):** a sample-efficient MuZero-family agent for discrete and continuous control with limited data — [arXiv 2403.00564](https://arxiv.org/abs/2403.00564)
- **DipLLM (ICML 2025, arXiv June 2025):** fine-tunes an LLM with autoregressive per-unit action factorization toward an equilibrium-policy objective. It surpasses Cicero's strategic agent using about 1.5% of Cicero's data, but that figure is estimated from GPU usage — [arXiv 2506.09655](https://arxiv.org/abs/2506.09655); [PMLR](https://proceedings.mlr.press/v267/xu25b.html)
- **HexMachina / "Agents of Change" (arXiv 2506.04651, v2 Oct 2025):** self-evolving LLM agents on Catan (built on Catanatron). The continual learner tends to converge on shallow heuristics — [arXiv 2506.04651](https://arxiv.org/abs/2506.04651)
- **PyTAG (2024):** a tabletop-games multi-agent RL framework that suggests LLM agents could propose Catan trades — [arXiv 2405.18123](https://arxiv.org/html/2405.18123v1)
- **CARLA:** an open-source 4-player Catan PPO self-play agent on a deterministic engine. This is a project, not a peer-reviewed paper — [GitHub](https://github.com/rafxrs/carla)

### Inferences
- The cheapest credible recipe for Catan in 2026, inferred from the above:
  1. Use a fast engine.
  2. Imitate strong heuristic or search bots.
  3. Run self-play RL (PPO or Gumbel AlphaZero with chance nodes) against a league of past checkpoints and heuristic bots.
  4. Shape reward with a learned VP or win-probability potential, as in Suphx.
  5. Use oracle-guided critics or teachers that see hidden hands.
  6. Optionally add an LLM layer only for natural-language trading with humans.
- DipLLM suggests LLM fine-tuning can substitute for some specialist RL in negotiation games, but it is a single unreplicated result.

### Gaps
- Search results from Oct–Nov 2026 surfaced titles such as "EpiAgent" (arXiv 2610.40227) and a Hearthstone Battlegrounds LLM-research-agent paper (arXiv 2610.33845). They were not fetched or verified, so their claims are unknown.
- No 2024–2026 paper on superhuman Catan play was found.
- No primary source was found for recent real-time mobile game agents beyond Honor of Kings (2020). Clash Royale-specific agents were not covered.
