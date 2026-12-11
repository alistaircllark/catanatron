# Can a hobbyist or small lab train a Catan bot that beats top humans with deep RL?

Research notes compiled 2026-11-24. Every claim is dated where the source gives a date. Bot-vs-bot win rates from different projects are **not directly comparable** because they use different player counts, AlphaBeta depths, hidden-information handling and victory-point targets.

## Q1. What have self-play RL and AlphaZero-style methods achieved in multi-player, stochastic, hidden-information games, how much compute did they use, and did they reach expert-human level?

### Takeaway
Expert or superhuman play has been shown in 3–4 player stochastic imperfect-information **card** games:
- Mahjong: Suphx, 44 GPUs for 2 days per agent.
- Dou Dizhu: DouZero, one 4-GPU server for days to weeks.
- Generals.io (2-player): 4 GPUs for 7 days. This was submitted in June 2026 and is the clearest recent example of a hobbyist-scale budget reaching superhuman play.

For Catan itself, I found no published result of any agent beating strong humans. All the Catan RL work I found reports results only against bots, and most of it is 1v1.

### Cited Findings
**Mahjong (Suphx)**
- Suphx, 4-player Riichi Mahjong (Microsoft, arXiv March 2020), trained each agent on 44 GPUs: 4 Titan XP for the parameter server and 40 K80s for self-play workers, for two days. Evaluating one agent took another 20 K80s for two days. — [Suphx paper](https://arxiv.org/pdf/2003.13590)
- Suphx reached 10 dan on Tenhou. The paper says its stable rank "surpasses most top human players". A secondary source gives the stable rank as 8.74 dan versus about 7.4 for top humans. — [Suphx paper](https://arxiv.org/pdf/2003.13590); [MDPI review, 2022](https://www.mdpi.com/1999-4893/15/8/282)

**Dou Dizhu (DouZero)**
- DouZero, 3-player Dou Dizhu (ICML 2021), uses Deep Monte Carlo. It was trained on one server with four 1080 Ti GPUs and 48 CPU processors. It beat the supervised baseline after 2 days and the prior state of the art, DeltaDou, within 10 days. — [DouZero paper](https://arxiv.org/pdf/2106.06135)
- A later paper (arXiv 2509.01328, 2025) says DouZero trained for 30 days on 4 × 1080 Ti. The 10-day and 30-day figures probably refer to different milestones. — [Can LLMs Master Complex Card Games?](https://arxiv.org/pdf/2509.01328)

**Generals.io**
- "Superhuman AI for Generals.io Using Self-Play Reinforcement Learning" (Straka, Lisý, Schmid; arXiv v1 22 June 2026, v2 18 Oct 2026). Key points:
  - Method: a transformer trained with plain policy-gradient self-play on sparse win/loss reward. It used no league, no reward shaping and no human data.
  - Compute: 7 days on 4 GPUs. They released a JAX simulator running at more than 40M frames/s on one GPU.
  - Results: ranked 1st in all ten weekly standings during a two-month deployment on the public 1v1 ladder, and beat the two strongest humans 189–67 and 32–18.
  - Caveat: this game is 2-player. — [arXiv 2606.23348](https://arxiv.org/abs/2606.23348)

**Big 2 and Ticket to Ride**
- Big 2, 4-player (Charlesworth, AAAI-19 RLG workshop, 2018): PPO self-play reached a level above amateur players. The human evaluation was small, and the author notes the game has high score variance. — [Charlesworth 2018](https://arxiv.org/html/1808.10442v1); [workshop PDF](https://rlg.mlanctot.info/papers/AAAI19-RLG-Paper02.pdf)
- Big 2, 2026 preprint (arXiv 2605.28863): PPO beats MC-Q, SARSA and Q-learning against random, greedy and heuristic bots. Entropy regularisation helps. There was no human evaluation. — [arXiv 2605.28863](https://arxiv.org/html/2605.28863v2)
- Ticket to Ride (published around 2023): PPO self-play beat the other RL agents in a round robin. I found no claim of human-level play. — [ResearchGate](https://www.researchgate.net/publication/371649650_Reinforcement_Learning_Agents_Playing_Ticket_to_Ride_--_a_Complex_Imperfect_Information_Board_Game_with_Delayed_Rewards)

**Splendor and Azul**
- Splendor: a Swedish thesis aimed for superhuman play, but the outcome could not be confirmed from the snippet. — [DiVA thesis](https://www.diva-portal.org/smash/get/diva2:1779339/FULLTEXT01.pdf)
- A GitHub project describes a fast CPU AlphaZero for 2+ player games, including Catan, Splendor and Azul. It is code only, with no benchmarked strength claims. — [GitHub self-play topic](https://github.com/topics/self-play)

**Catan-specific work**
- Pfeiffer (around 2004): hierarchical RL with model trees, trained by self-play in a Java simulation. A simple heuristic high-level policy combined with learned behaviours could beat a human opponent. This was an anecdotal, single-human result. — [Pfeiffer PDF](https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.561.6293&rep=rep1&type=pdf)
- Gendre & Kaneko, "Playing Catan with Cross-dimensional Neural Network" (arXiv 2008.07079, 2020): policy gradient plus self-play with a multi-input network. It beat the jSettlers baseline bot. There was no human evaluation. — [arXiv 2008.07079](https://arxiv.org/html/2008.07079.pdf)
- Utrecht thesis "Actor-Critic Catan": an actor-critic RL thesis. Results were not checked here. — [UU thesis](https://studenttheses.uu.nl/bitstream/handle/20.500.12932/40638/Reinforcement%20Learning%20Catan%20Thesis.pdf?sequence=1&isAllowed=y)

### Inferences
- Card games show that expert-human level in 3–4 player stochastic imperfect-information games is within reach of a single multi-GPU server running for days to weeks. The deciding factor is a **very fast simulator**: Generals.io used a JAX simulator at 40M frames/s, and DouZero relied on many CPU actors.
- Catanatron is pure Python, so it is probably orders of magnitude slower than these simulators. A port to C++, Rust or JAX, or heavy vectorisation, is likely the main engineering cost. This is an inference; I did not benchmark it.
- Catan has a long horizon, around 60–100+ decisions per player per game in typical simulator games (unverified estimate), and many action types. It is closer to Mahjong or Dou Dizhu in stochasticity, but it adds board geometry and **free-form player trading**, which none of the successful card-game agents had to handle.

### Gaps
- I did not verify any public 3–4 player AlphaZero result for Azul, Splendor, 7 Wonders, Kingdomino, Carcassonne or Risk. Searches returned theses and repos without human-level claims.
- I did not fetch the Hanabi literature (cooperative, so less relevant).
- I did not fetch Pluribus (6-player poker, Science 2019) in this session. It is the canonical multiplayer imperfect-information superhuman result and was trained cheaply on CPUs. The report writer should verify it before citing.

## Q2. Which algorithms suit 4-player general-sum stochastic games?

### Takeaway
The approaches with working multiplayer results are model-free self-play methods:
- PPO or policy-gradient self-play (Big 2, Ticket to Ride, Generals.io, Catan repos)
- Deep Monte Carlo (DouZero)
- Distributed policy-gradient RL with supervised pre-training and oracle guiding (Suphx)

Search-based game-theoretic methods (ReBeL, Student of Games) have guarantees only for 2-player zero-sum games. Stochastic MuZero has been demonstrated only on 2048 and backgammon. For Catan, the practical recipe that has appeared in 2026 hobby repos has four steps:
1. Imitate a strong heuristic bot.
2. Run PPO self-play against an opponent pool.
3. Add determinized MCTS at inference time.
4. Average over beliefs about hidden cards.

### Cited Findings
- AlphaZero was designed for 2-player, deterministic, zero-sum, perfect-information games, so multiplayer and imperfect-information games need adapted methods. A "Multiplayer AlphaZero" (2019) variant uses a vector-valued value head. — [Science AlphaZero paper](https://www.science.org/doi/10.1126/science.aar6404); [Emergent Mind overview](https://www.emergentmind.com/topics/alphazero)
- Stochastic MuZero (early 2022) handles stochasticity with afterstates and chance codes. It was demonstrated on 2048 and backgammon. I found no source testing it on multiplayer imperfect-information games. MuZero-family methods need much more compute than AlphaZero. — [MuZero, Wikipedia](https://en.wikipedia.org/wiki/MuZero); [MiniZero comparison](https://arxiv.org/pdf/2310.11305)
- DouZero's Deep Monte Carlo (Monte Carlo returns, action encoding and parallel actors) handled a huge combinatorial action space on 4 GPUs. — [DouZero](https://arxiv.org/pdf/2106.06135)
- The Big 2 PPO work found entropy regularisation important to stop the policy collapsing to deterministic play in 4-player self-play. — [arXiv 2605.28863](https://arxiv.org/html/2605.28863v2)
- Generals.io found that plain self-play with no league worked. An EMA of the parameters was the stronger deployment policy, and training only on top-advantage samples halved iteration cost. — [arXiv 2606.23348](https://arxiv.org/abs/2606.23348)

**Catan repos (2026)**
- **mcrco/catanrl** (2-player, ©2026; best experiment tag ends "20261001"):
  - Method: DAgger imitation of Catanatron's ValueFunctionPlayer, then multi-agent PPO with a central critic, then MCTS at deployment. Uses a graph network ported from "Canopy Nexus-v3".
  - Win rates vs ValueFunctionPlayer:
    - Raw policy with belief averaging: 89.65% (n=2000)
    - Determinized MCTS, 256 simulations: 90.5%
    - MCTS, 1024 simulations, sees hidden cards: 92.7%
  - Compute is not reported in the README. — [GitHub mcrco/catanrl](https://github.com/mcrco/catanrl)
- **vaibhavsiingh/catan-bots** (1v1, 2026):
  - A behaviour-cloned and PPO-trained entity-token transformer reached 76.7% (opponent unclear, probably ValueFunctionPlayer).
  - The strongest agent is "distill". It is not pure RL: it combines the value function, a planner, a learned opening model and a 3-MLP ensemble.
  - Expert-iteration fine-tuning and value averaging over chance gave no measurable gain. — [GitHub vaibhavsiingh/catan-bots](https://github.com/vaibhavsiingh/catan-bots)

### Inferences
- **Recommended stack for hobbyist or small-lab scale:**
  1. Behaviour-clone Catanatron's ValueFunction or AlphaBeta bots, which supply unlimited free labels.
  2. Run PPO self-play with a historical opponent pool and entropy regularisation.
  3. Use a GNN or transformer over the hex graph.
  4. Add determinized or IS-MCTS at inference.

  This matches what the 2026 repos converged on.
- ReBeL and Student of Games rely on public-belief-state search that is sound for 2-player zero-sum games. In 4-player general-sum Catan their equilibrium guarantees do not hold, and the public belief state over hidden hands is large. This is background knowledge, not verified this session.

### Gaps
- I did not fetch the ReBeL or Student of Games papers this session, so their exact compute and multiplayer caveats are unverified.
- None of the Catan repos report training GPU-hours.

## Q3. How do these approaches handle player-to-player trading and kingmaking, and is LLM-based negotiation relevant?

### Takeaway
Current Catan RL agents mostly avoid trading entirely: they mask trade actions or never propose trades. Kingmaking is unaddressed in the Catan RL literature I found. Cicero (Diplomacy, 2022) is the existence proof for coupling an RL planner with a language model for negotiation, and it reached the top 10% of humans. For Catan, LLM work so far (HexMachina, 2025) has focused on code-evolving strategy, not negotiation.

### Cited Findings
- guidodinello/catan (issue opened 29 Sep 2026):
  - The RL agent "never proposes trades and always rejects them" because trade actions are masked.
  - The issue says trade heads are needed before a fair human match that includes trading.
  - The RL agent (checkpoint `catan_bc_ft_long`) won 94.6% of 4-player games against 3 random agents but only 20.7% against 3 HeuristicAgents (n=4000). That is below the 25% expected by chance.
  - Neither agent had been tested against humans. — [GitHub issue #26](https://github.com/guidodinello/catan/issues/26)
- Deep RL for Catan trade negotiation dialogue (Cuayáhuitl et al., arXiv 1511.08099, 2015): 160-feature state and 73 actions. It reported the highest win rates at the time against the baseline agents in a trading-only setting. — [arXiv 1511.08099](https://arxiv.org/html/1511.08099)
- Cicero (Meta, Science, Nov 2022) on webDiplomacy:
  - It combines an RL/planning model for moves with a language model for negotiation.
  - It scored more than double the average human score and placed in the top 10% of players with more than one game (40 games, 82 humans).
  - Experts judged about 10% of its messages inconsistent with its plan or the game state. — [Meta AI Cicero](https://ai.meta.com/research/cicero/); [PubMed abstract](https://pubmed.ncbi.nlm.nih.gov/36413172/); [Gizmodo](https://gizmodo.com/meta-ai-cicero-diplomacy-gaming-1849811840)
- HexMachina, "Agents of Change" (arXiv 2506.04651; v1 June 2025, v2 Oct 2025):
  - LLM agents discover the Catanatron API and then evolve a compiled code player through simulation.
  - It won 54% against AlphaBeta. Other sources describe this as 2-player, 10-point games.
  - It outperforms prompt-only LLM agents. — [arXiv 2506.04651](https://arxiv.org/abs/2506.04651)
- 2026 negotiation research cautions that "Counterparty Modeling is Not Strategy: The Limits of LLM Negotiators". I saw the title only. — [arXiv 2605.16575](https://arxiv.org/pdf/2605.16575)

### Inferences
- Trading is a major gap between bot-vs-bot benchmarks and human play. Humans on colonist.io trade constantly, and an agent that refuses all trades gives up value and is exploitable in social dynamics.
- A tractable middle ground is a structured trade action space: propose X-for-Y to a specific player, accept, reject, or counter. This needs no natural language, and colonist.io trades are structured UI offers anyway.
- LLM negotiation is only needed for chat-based persuasion. It is not needed for the standard colonist trade UI, so Cicero-level language machinery is probably unnecessary.
- Kingmaking and leader-bashing in 4-player general-sum self-play can make self-play converge to policies that are poorly calibrated against humans. Mitigations to consider: train against mixed populations including heuristic bots, and use rank-based or win-only rewards. This is an inference; I found no Catan-specific study.

### Gaps
- I found no published study of kingmaking or coalition behaviour in Catan RL.
- I found no LLM-vs-human Catan trading evaluation.

## Q4. How could an agent be evaluated against top Catan humans, and what do colonist.io's terms of service and ethics allow?

### Takeaway
The colonist.io Terms (last updated 6 Oct 2026) ban scraping and data collection. They also ban using the internal APIs or private endpoints "in any manner" without written authorisation, and using Service content to train AI or ML models without prior written authorisation. They have no explicit "bot" clause, but running an automated agent on the ranked ladder would in practice require API or endpoint access, so it needs Colonist's written permission. Ethically, the Generals.io (2026) and Cicero (2022) deployments show the precedent: sanctioned or disclosed ladder play.

### Cited Findings
- Colonist.io Terms of Service, last updated 6 Oct 2026, prohibit:
  - "Scraping, crawling, or indexing any portion of the Service, including but not limited to user profiles". This covers replays, leaderboards and statistics.
  - "Accessing or using the Service's internal APIs, private endpoints, or data structures in any manner" without written authorisation.
  - Using Service content or data to train or improve AI/ML models without prior written authorisation.
  - The terms also say users are responsible for all activity under their account. — [colonist.io/terms](https://colonist.io/terms)
- The terms contain no explicit anti-cheat or "bot" clause. — [colonist.io/terms](https://colonist.io/terms)
- Colonist offers built-in bots and ranked modes; players can "train against bots". — [App Store listing](https://apps.apple.com/us/app/-/id6444831129)
- Precedents for human evaluation:
  - Generals.io agent: deployed on the public 1v1 ladder for two months and ranked 1st weekly. The paper's abstract does not say whether the deployment was sanctioned. — [arXiv 2606.23348](https://arxiv.org/abs/2606.23348)
  - Cicero: played anonymously on webDiplomacy, and players were largely unaware they faced an AI. — [Meta AI Cicero](https://ai.meta.com/research/cicero/)
  - Suphx: evaluated by Tenhou dan rank on an official platform. — [Suphx](https://arxiv.org/pdf/2003.13590)
- The guidodinello/catan project (Sep 2026) proposes a small human protocol: one human versus three bots of one kind, seats rotated, at least about 10 games per bot kind, Wilson confidence intervals, and the human's self-rated skill recorded. — [GitHub issue #26](https://github.com/guidodinello/catan/issues/26)
- Catan has high variance. The vaibhavsiingh harness uses paired boards and seats with identical dice and reports about ±4-point confidence intervals at 300 games. Big 2 authors likewise caution that human-evaluation results are noisy. — [catan-bots](https://github.com/vaibhavsiingh/catan-bots); [Charlesworth 2018](https://arxiv.org/html/1808.10442v1)

### Inferences
**Practical evaluation path**
1. Bot gauntlet in Catanatron: 4-player, with trading, many thousands of games, duplicate dice and seat rotation.
2. Recruited strong human players (for example, top colonist ladder players or tournament players) in private lobbies or a custom UI, with informed consent.
3. Only with Colonist's written permission, a disclosed bot account on the ladder.

**Statistics**
- 4-player win-rate estimates need hundreds of games for ±5pp confidence intervals. Baseline is 25%. Human sessions of 10–50 games can only detect large effects.

**Ethics and terms**
- Undisclosed bot play on human ladders deceives opponents and distorts ratings.
- Scraping colonist replays for imitation-learning data is also barred by the terms. Human-game imitation data therefore needs permission or another source, such as data you collect yourself with consent.

### Gaps
- I found no public statement from Colonist staff specifically about bots on ranked play, and no official research or API program.
- I did not find the colonist rating system details (ELO/karma specifics), or the identities and win rates of top players, to define the "best humans" target.

## Q5. Has anyone publicly reported training RL agents on catanatron-gym, and what win rates did they get against its AlphaBeta and ValueFunction bots?

### Takeaway
Yes, in several 2025–2026 public repos, almost all **1v1**.

| Project | Agent | Win rate | Opponent |
|---|---|---|---|
| mcrco/catanrl | RL + MCTS | about 90–93% | ValueFunction |
| mcrco/catanrl | RL | about 66–70% | AlphaBeta (per search snippet) |
| vaibhavsiingh/catan-bots | PPO | 76.7% | ValueFunction |
| vaibhavsiingh/catan-bots | hybrid "distill" | about 84% | AlphaBeta |
| HexMachina | LLM-evolved code | 54% | AlphaBeta |

In the one 4-player RL result I found (guidodinello), the agent lost to heuristic bots at 20.7%. The repo is not catanatron-based, as far as I could tell.

### Cited Findings
- catanatron-gym's own docs state the best bot is AlphaBetaPlayer with n=2. — [libraries.io catanatron-gym](https://libraries.io/pypi/catanatron-gym)
- mcrco/catanrl: 69.7% versus AlphaBeta going first and 66.0% going second (1000 games). This figure comes from the search snippet; the README fetch showed only the ValueFunction numbers of 89.65–92.7%. — [GitHub mcrco/catanrl](https://github.com/mcrco/catanrl)
- vaibhavsiingh/catan-bots (1v1, 10 VP, dev cards hidden, paired seats and dice, 300 games):
  - "distill": 84.7% versus ValueFunction, 84.0% versus AlphaBeta depth 2, and 83.3% versus AlphaBeta depth 3 with hidden cards visible.
  - PPO agent: 76.7%.
  - The author says catanatron's README claim (AlphaBeta 80% vs ValueFunction over 25 games) did not replicate: they found AlphaBeta roughly level with ValueFunction over 300 games.
  - The repo has 0 stars and is unreviewed. — [GitHub vaibhavsiingh/catan-bots](https://github.com/vaibhavsiingh/catan-bots)
- midori11111111/catan-challenger-research: a non-RL learned-opening policy reached 76.8% versus AlphaBeta depth 2. Earlier results were discarded after an adapter bug. — [GitHub catan-challenger-research](https://github.com/midori11111111/catan-challenger-research)
- HexMachina: an LLM-evolved Catanatron player won 54% against AlphaBeta. — [arXiv 2506.04651](https://arxiv.org/abs/2506.04651)
- A UVA course report, "Reinforcement Learning in Catan" (Whelan), exists. Its results were not fetched. — [PDF](https://sidhardhburre.com/CS6501RL/final.pdf)

### Inferences
- Beating Catanatron's AlphaBeta in 1v1 is now a solved hobbyist milestone: multiple independent 2026 repos exceed 65–90%.
- It is a weak proxy for human expertise. It is 2-player, has no trading, and AlphaBeta itself is only depth-2 with a hand-tuned heuristic.
- The real open frontier is 4-player play with trading against strong humans. No public evidence shows any bot at expert-human level there as of Nov 2026.

### Gaps
- Training compute (GPU-hours, environment steps) is unreported in all Catanatron-based repos I examined.
- I did not search the catanatron GitHub issues and discussions directly.
- There are no reported 4-player catanatron-gym results against AlphaBeta.
