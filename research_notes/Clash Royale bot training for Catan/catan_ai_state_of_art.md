# State of the Art in Settlers of Catan AI (as of 2026-11-24)

Research method: about 25 web searches and fetches, plus a read of this repo's own `docs/BLOG_POST.md`, which is the Catanatron author's "5 Ways NOT to Build a Catan AI" post. Medium returned 403, so I used the local copy instead. Three PDFs could not be fetched as text, so I extracted them with pdftotext and quote numbers from that text.

## 1. Which Catan bots exist, how were they built, and how strong are they?

### Takeaway
No Catan AI has a published, credible claim to strong-human or superhuman play as of late 2026. Reading the results together, the main lines of work are:
- **Classical heuristic and search bots:** JSettlers2 robots, and Catanatron's ValueFunction and AlphaBeta players.
- **MCTS variants:** Szita et al. 2009, and Dobre and Lascarides' POMCP from 2018, which was the academic state of the art for full rules including trading.
- **Small-scale deep RL / Expert Iteration:** Gendre and Kaneko 2020, Driss and Cazenave 2022, and hobby PPO and AlphaZero repos up to 2026.
- **LLM agents from 2025–2026:** HexMachina, CatanBench and InfiniteBM. These are evaluated almost entirely against Catanatron bots or each other, not against strong humans.

### Cited Findings

**Foundational, pre-2015**
- Pfeiffer (2004) built the earliest learning agent, using model trees trained through self-play. Branca and Johansson (2007) used multi-agent systems. Both are as summarised in Driss and Cazenave's related-work section — [Deep Catan, Driss & Cazenave (AAAI-format, 2022)](https://www.lamsade.dauphine.fr/~cazenave/papers/DeepCatan.pdf)
- Szita, Chaslot and Spronck, "Monte-Carlo Tree Search in Settlers of Catan" (ACG 2009, Springer LNCS 2010). They used MCTS on a perfect-information variant, with development cards made public and no trading. The abstract claims "considerable playing strength" compared with existing heuristics — [Springer](https://link.springer.com/doi/10.1007/978-3-642-12993-3_3); [researchr](https://researchr.org/publication/SzitaCS09)
  - A secondary summary says the agent, SmartSettlers, won about 49% of 3-player games against computer opponents. I could not verify this against the primary text — [Sciworthy](https://sciworthy.com/can-a-computer-learn-to-play-settlers-of-catan/)
  - Driss and Cazenave note that standard MCTS with 10,000 simulations "could still be beaten easily". Szita et al. needed heuristic action selection inside MCTS plus "virtual wins" — [Deep Catan](https://www.lamsade.dauphine.fr/~cazenave/papers/DeepCatan.pdf)
  - The Catanatron author reports that in the Szita paper "even with 10,000 simulations per turn, the author would fairly easily beat it" — [Catanatron blog post (local docs/BLOG_POST.md; Medium original)](https://medium.com/@bcollazo2010/5-ways-not-to-build-a-catan-ai-e01bc491af17)

**JSettlers / JSettlers2**
- JSettlers2 is an open-source Java Catan server and client with optional robot opponents. Robert S. Thomas originally wrote it as a dissertation project. STAC Project (Edinburgh) code was merged back in v2.5.00. The server can save completed game results to a database (`-Djsettlers.db.save.games=Y`) and starts 7 robots by default — [JSettlers2 GitHub](https://github.com/jdmonin/JSettlers2)
- The hand-coded JSettlers agent is "very often used as a base-line in Catan research" — [Sciworthy summary](https://sciworthy.com/can-a-computer-learn-to-play-settlers-of-catan/)
- A 2025 student report says most current Catan research benchmarks against the JSettlers agent — [Whelan, "Reinforcement Learning in Catan"](https://sidhardhburre.com/CS6501RL/final.pdf)

**Edinburgh STAC line of work (Lascarides, Guhe, Dobre, Keizer, Afantenos)**
- Guhe and Lascarides (CIG 2014), "Game Strategies for The Settlers of Catan". They modified the JSettlers strategy, which made the agent stronger, and corpus analysis showed it also became more human-like — [Edinburgh](https://homepages.inf.ed.ac.uk/alex/pubs/cig2014_gs.html)
- Keizer, Guhe, Dobre, Lascarides et al. (EACL 2017) used JSettlers as a testbed for trade negotiation and persuasion, with deep RL negotiation agents. In that work, humans and agents could play against each other — [ACL Anthology E17-2077](https://preview.aclanthology.org/moar-dois/E17-2077.pdf)
- Dobre and Lascarides, "POMCP with Human Preferences in Settlers of Catan" (AIIDE 2018) — [AAAI](https://cdn.aaai.org/ojs/13014/13014-52-16531-1-2-20201228.pdf)
  - The authors claim "the first purely machine learning agent that can address the complete set of game rules, including trading and partial observability."
  - Method: POMCP with actions clustered into rule-defined "types", typed rollouts, and preferences mined from only **60 human games**.
  - Its win rates against 3 baseline agents were roughly 31–53%, where 25% is parity. The best configuration was about 53.65%.
  - It beat the Stac heuristic agent: conditioned typed rollouts won 34.75% when all 3 opponents were Stac.
  - It also beat a version of itself using a supervised neural-network policy. POMCP-NN needed 3.3 s per decision against 2.1–2.2 s for POMCP-TS.
  - Trading was capped at 3 offers per turn "to not annoy human opponents".
  - There is no head-to-head evaluation against expert humans.
- Cuayáhuitl, Keizer and Lemon (2015) applied deep Q-learning to trading only. Xenou, Chalkiadakis and Afantenos (2019) applied deep Q-learning with an LSTM to trading — [cited in Deep Catan](https://www.lamsade.dauphine.fr/~cazenave/papers/DeepCatan.pdf)

**Deep RL and AlphaZero-style**
- Gendre and Kaneko, "Playing Catan with Cross-dimensional Neural Network" (arXiv 2008.07079, Aug 2020; submitted to ICONIP 2020). It is an RL agent, and the abstract claims it "can outperform jsettler, the best heuristic agent available". Driss and Cazenave describe it as an A2C variant on the 2-player game — [arXiv](https://arxiv.org/abs/2008.07079); [Deep Catan](https://www.lamsade.dauphine.fr/~cazenave/papers/DeepCatan.pdf)
- Driss and Cazenave, "Deep Catan" (LAMSADE, AAAI-format, 2022 copyright).
  - Setup: Expert Iteration with a CNN value network and a "Local Value Estimation" network, on 4-player imperfect-information rules. Player-to-player trades are refused, but bank trading is allowed.
  - Data: the first iteration trained on 800 self-play games, about 50k states, with value loss going from 0.2 to 0.1.
  - Result: UCTNet beat plain UCT in 60% of games. The scale is very small, and there is no human evaluation — [Deep Catan](https://www.lamsade.dauphine.fr/~cazenave/papers/DeepCatan.pdf)
- henrycharlesworth/settlers_of_catan_RL is a PPO self-play pipeline over parallel environments. It adds a forward-search mode that uses the policy as a rollout base for Monte Carlo planning — [DeepWiki](https://deepwiki.com/henrycharlesworth/settlers_of_catan_RL)
- Aggarwal, "Learning to Settle" (student report). The author found the Settlers-RL codebase hard to train on because its game logic was "undocumented, tightly coupled". They switched to a simplified environment with PPO and curriculum learning — [PDF](https://research.aniaggarwal.com/catan-rl.pdf)
- Whelan (UVA CS6501 course project) compared DQN, Double DQN and Dueling networks across model sizes and reward schemes — [PDF](https://sidhardhburre.com/CS6501RL/final.pdf)
- PyCatan (Medium, about mid-2025): RL against imitation-learning agents. The RL player averaged 5.47 VP against 3.24 VP for the IL player that copied a heuristic — [Medium, Hendriks](https://medium.com/@r.hendriks/teaching-an-ai-to-play-catan-72951011a0eb)
- jaime-catan (USC EE451, spring 2026) — [GitHub](https://github.com/Jaime888888/jaime-catan)
  - Method: a Rust/Burn AlphaZero-style system for 4-player Catan, using multiplayer PUCT with vector values, 254 actions, a 626-dimensional observation, and a 384-wide trunk with 4 residual blocks.
  - Training: iteration time is 95 s on an H100, and it ran for 600+ iterations.
  - Results: only checkpoint-versus-checkpoint arenas are reported, with iteration 320 winning 60%. There is no external baseline and no player-to-player trading.
- I found no peer-reviewed AlphaZero-scale paper on full 4-player Catan from 2024–2026. This is a search finding, not a sourced statement.

**Catanatron (bcollazo/catanatron)**
- It is a Python engine with a CLI and a Gymnasium environment (`catanatron/Catanatron-v0`). The CLI can emit game datasets as JSON or CSV. The README states the goal of building "the strongest Settlers of Catan bot possible" — [GitHub](https://github.com/bcollazo/catanatron)
- Results reported by the author in the blog post:
  - WeightedRandom won about 60% of 10,000 1v1 games against Random.
  - ValueFunctionPlayer, a hand-weighted feature value function with greedy 1-ply play, was "much better", and the author says it "may beat some first-timers".
  - Cross-Entropy Method and online DQN trained on random-play data failed. Class imbalance meant about 30% of samples were END_TURN.
  - Supervised value nets trained on random games beat Random but not ValueFunction.
  - Plain MCTS was too slow in Python, at about 3 s for 100 playouts per turn.
  - Self-play TD learning beat Random about 80% after roughly 8 hours, but stayed below ValueFunction.
  - AlphaBetaPlayer (depth 2, ValueFunction heuristic) beat ValueFunction 53–47 over 100 games. The author says it is "definitely not superhuman" and "plays monopolies promptly", showing poor long-term planning.
  - Source for all of the above: [Catanatron blog post (repo docs/BLOG_POST.md)](https://medium.com/@bcollazo2010/5-ways-not-to-build-a-catan-ai-e01bc491af17)
- The Leiden 2025 thesis describes Catanatron as having "stagnated in the past couple of years" and as "mostly constrained to one on one play" — [Piszczek, Leiden BSc thesis, 28 Jun 2025](https://theses.liacs.nl/pdf/2024-2025-PiszczekWWiktor.pdf)
- HexMachina also treats AlphaBeta as "the strongest human-crafted baseline" in Catanatron — [arXiv 2506.04651](https://arxiv.org/abs/2506.04651)

**LLM agents (2025–2026)**
- "Agents of Change: Self-Evolving LLM Agents for Strategic Planning" (Belle, Barnes, Amayuelas, Bercovich, X.E. Wang, W. Wang; arXiv 2506.04651, v1 5 Jun 2025, v2 13 Oct 2025). Its HexMachina system has an LLM evolve compiled player code rather than reason turn by turn. It reaches a **54% win rate** against Catanatron's AlphaBeta and beats prompt-driven agents such as ReAct and Reflexion — [arXiv](https://arxiv.org/abs/2506.04651)
- CatanBench (SoumilRathi/catanbench; updated around Aug 2026) has frontier LLMs play full Catanatron games against each other and against Catanatron bots — [GitHub](https://github.com/SoumilRathi/catanbench)
  - Ratings use Bradley-Terry with Random fixed at 1000: GPT-5.5 2019, Claude Opus 4.8 1992, Gemini 3.1 Pro 1986, Grok 4.5 1903.
  - The README says frontier models won **23 of 24** games against a bot ladder whose strongest bot is AlphaBeta.
  - The sample is small, and the README says nothing about trading support.
- InfiniteBM Catan ladder (updated 2026-05-28) is an LLM-vs-LLM Bradley-Terry Elo ladder covering negotiation and planning, with very wide intervals of ±405–927 — [benchmarklist.com](https://benchmarklist.com/benchmarks/infinitebm_catan/)
  - GPT-OSS 120B: 1959 (5 games)
  - Claude Sonnet 4.6: 1806 (24 games)
  - Claude Opus 4.7: 1740
  - GPT-5.4: 1106
  - GPT-5.4 Mini: 590
  - Claude Haiku 4.5: 358
- A June 2025 article describes LLM agents that refine their own Catan play on Catanatron. It appears to be popular coverage of the same HexMachina line — [Canadian Technology Magazine](https://canadiantechnologymagazine.com/llm-ai-agents-self-improving-settlers-of-catan/)

**Commercial bots (Colonist.io, Catan Universe)**
- The Leiden thesis author says Colonist's bots fill in when players leave and can be played in practice games, but are "far from human level play" — [Piszczek 2025](https://theses.liacs.nl/pdf/2024-2025-PiszczekWWiktor.pdf)
- A Colonist feature-request thread asks for difficulty levels, and a user says current bots are at about "medium" — [colonist featureupvote](https://colonist.featureupvote.com/suggestions/71216/bot-difficulty-levels)
- Users report specific weaknesses — [blocking thread](https://colonist.featureupvote.com/suggestions/119361/bots-obsession-to-block-multiple-players-often-gives-the-leader-even-more-of-an-); [robber thread](https://colonist.featureupvote.com/suggestions/51020/improve-bot-robber-placement)
  - The bots block multiple players instead of the leader, which "gives the leader even more of an advantage".
  - Robber placement is naive.
- The Leiden thesis also mentions testing against "hard bots on colonist website", so some difficulty tiering exists — [Piszczek 2025](https://theses.liacs.nl/pdf/2024-2025-PiszczekWWiktor.pdf)

### Inferences
- **No established strongest bot.** There is no shared benchmark across these lines of work. JSettlers, Stac, Catanatron AlphaBeta and Colonist bots are each used as "the baseline" in different papers, and no cross-comparisons exist.
- **Positive results only beat weak baselines.** Every positive result, from Gendre and Kaneko through Deep Catan, POMCP and HexMachina, is a modest margin over a heuristic bot. Typical results are 35–55% in a 4-player setting where parity is 25%, or about 54% in Catanatron setups.
- **LLM benchmarks run on Catanatron.** Catanatron appears to have become the de facto LLM benchmark substrate in 2025–26. The finding that frontier LLMs beat AlphaBeta 23/24 times, which is small-sample and self-reported, suggests the classical baseline bar is low.
- **AlphaZero-style work is hobby-scale.** It consists of course projects with GPU-hours of compute, not lab-scale efforts like those for Go, Stratego (DeepNash) or Diplomacy (Cicero).

### Gaps
- I could not access the full text of Szita et al. 2009 to verify the 49% figure or the human anecdotes.
- I could not find a published description of the Catan Universe AI (Asmodee/USM) or of how Colonist's bots are built. I found nothing reliable on either.
- Pfeiffer (2004) model-tree results were not retrieved firsthand.
- I did not verify the HexMachina paper's full results tables, the LLMs it used, or its VP numbers.
- CatanBench's headline numbers come only from its README. I did not verify them against game logs or check how many games each model played.
- Several 2026 repo claims are self-reported and not peer-reviewed.

## 2. Has any Catan AI beaten top or expert human players, and what human evaluation exists?

### Takeaway
No. I found no evidence of any Catan AI beating top or expert humans in a controlled study, tournament, or high ranked-ladder result. The only quantitative online-ranked evaluation I found is a 2025 Leiden BSc thesis. Its Catanatron-based max^n bot reached only Colonist Bronze 2 (about 1200 rating, against a top player at 1982), with 12.5–15% win rates in 4-player ranked games, where 25% is parity.

### Cited Findings
- **Piszczek (Leiden LIACS BSc thesis, 28 Jun 2025, supervisor Mike Preuss)** — [PDF](https://theses.liacs.nl/pdf/2024-2025-PiszczekWWiktor.pdf)
  - Setup: the board was read from Colonist via computer vision and template matching, then translated into Catanatron. The bot ran max^n search with Catanatron's value function for up to 10 s and 10,000 leaf nodes, with about 1 ms per evaluation. An LLM fine-tuned with LoRA on Colonist chat produced persuasion messages.
  - Evaluation: each variant played **40 ranked games** on Colonist.
  - **Base model:** Bronze 2, rating **1196** against the top player's 1982 at the time, **12.5% win rate**, 5.66 VP on average.
  - **"Alternative" model**, which always assumes the opponent will make the exploitable mistake: rating **1234**, **15% win rate**, 6.36 VP on average. It was the best of the three variants.
  - The chat-enabled model performed similarly or slightly worse. The author attributes this to humans overestimating the bot because it chatted, and to annoyance at artificial-sounding language.
  - Diagnosed weaknesses:
    - Too little search depth in initial placement, with about 13,320 first-and-second settlement-road combinations before considering opponents.
    - Over-valuing having all 5 resources, a carry-over from 1v1 tuning.
    - Over-rating open expansion spots.
- Dobre and Lascarides (2018) report no expert-human evaluation. They limited trade offers so as not to annoy human opponents, which suggests mixed human-agent play was envisaged — [AIIDE 2018](https://cdn.aaai.org/ojs/13014/13014-52-16531-1-2-20201228.pdf)
- Keizer et al. (2017) ran evaluations with human participants in JSettlers, focused on trade negotiation, not overall strength against experts — [E17-2077](https://preview.aclanthology.org/moar-dois/E17-2077.pdf)
- Szita et al. (2009): the author could "fairly easily" beat the MCTS agent with 10,000 simulations, as relayed by Catanatron's author and by Driss and Cazenave — [Catanatron blog](https://medium.com/@bcollazo2010/5-ways-not-to-build-a-catan-ai-e01bc491af17); [Deep Catan](https://www.lamsade.dauphine.fr/~cazenave/papers/DeepCatan.pdf)
- Catanatron's author says AlphaBeta is "definitely not superhuman" — [blog](https://medium.com/@bcollazo2010/5-ways-not-to-build-a-catan-ai-e01bc491af17)
- The Leiden thesis contrasts Cicero's human-level Diplomacy play and states "The same has not yet been achieved for Catan" (2025) — [Piszczek 2025](https://theses.liacs.nl/pdf/2024-2025-PiszczekWWiktor.pdf)

### Inferences
- **The strength ceiling is "mediocre club player".** The Colonist ranked data point (about 1200, Bronze) is the only hard anchor. It suggests a well-engineered Catanatron search bot sits around low-to-mid amateur level in 4-player online play.
- **Elo is a usable but slow metric.** Colonist's ranked Elo gives a real human benchmark, but it needs 10 placement games plus about 30 more to converge, which makes it expensive per variant. The bot also has to be driven through screen scraping, because Colonist has no API.

### Gaps
- I found no tournament results such as a Catan World or National Championship involving an AI.
- I found no Reddit or Discord reports of a bot reaching high Colonist ranks. My one search for Reddit content returned none.
- I found no LLM agent evaluated against humans in ranked play.

## 3. What makes Catan hard for AI?

### Takeaway
Catan combines several hard features in one game:
- 4-player general-sum or "first to 10" play with coalitions against the leader
- dice and draw stochasticity
- hidden information (development cards, and hands partly hidden after steals)
- an open-ended, social player-to-player trading channel
- a large branching factor and long horizon
- a combinatorially large, high-leverage initial placement phase

Most published agents remove trading, multiplayer, or hidden information to make progress.

### Cited Findings
- Dobre and Lascarides tabulate Catan against Go — [AIIDE 2018](https://cdn.aaai.org/ojs/13014/13014-52-16531-1-2-20201228.pdf)
  - Catan is stochastic, has partially observable moves and is imperfect-information. Go is none of these.
  - Average depth is about 250 and branching factor about 65.
  - The initial state space is about 1.2×10^15 boards, against 1 for Go.
  - There are 1882 actions in 8 action types, 4 players, and at least 2 actions per turn.
  - They note that "trading creates cycles that are difficult to manage with random rollouts", which they address with typed rollouts.
- Driss and Cazenave say that 2-player Catan "is very different from the 4-player one": there are three opponent moves between turns, more blocking, and less room to expand. Their own agent still refuses player trades — [Deep Catan](https://www.lamsade.dauphine.fr/~cazenave/papers/DeepCatan.pdf)
- Szita et al. needed to make development cards public and remove trading — [Sciworthy](https://sciworthy.com/can-a-computer-learn-to-play-settlers-of-catan/)
- Social and kingmaking dynamics — [Piszczek 2025](https://theses.liacs.nl/pdf/2024-2025-PiszczekWWiktor.pdf)
  - Table talk is used to make the three losing players gang up on the leader. "it is barely ever clear who is in the best position".
  - Human opponents "get angry when one does not block the winning player".
  - The bot had to put its robber and blocking weight on the leading opponent.
- Initial placement has about 13,320 own settlement-road combinations before opponents respond. This exceeded the thesis bot's 10,000-leaf budget and was its biggest weakness — [Piszczek 2025](https://theses.liacs.nl/pdf/2024-2025-PiszczekWWiktor.pdf)
- Colonist's bot blocks the wrong players and so helps the leader — [colonist featureupvote](https://colonist.featureupvote.com/suggestions/119361/bots-obsession-to-block-multiple-players-often-gives-the-leader-even-more-of-an-)
- RL-specific difficulties — [Catanatron blog](https://medium.com/@bcollazo2010/5-ways-not-to-build-a-catan-ai-e01bc491af17)
  - Class imbalance: END_TURN makes up about 30% of decisions.
  - Learning from random-play data is "garbage data".
  - There is poor long-horizon planning, such as playing Monopoly immediately.
- In a multiplayer adaptation of AlphaZero, "some mechanism is required" for the other players' actions. The jaime-catan repo uses vector-valued multiplayer PUCT for this — [Neural MCTS review, arXiv 2303.08060](https://arxiv.org/pdf/2303.08060); [jaime-catan](https://github.com/Jaime888888/jaime-catan)
- Prompt-based LLM agents lose strategic consistency over long games as context grows. This motivated HexMachina's code-evolution approach — [arXiv 2506.04651](https://arxiv.org/abs/2506.04651)
- Hidden hands: Colonist's log reveals stolen-card identities to the stealing player only. Inferring opponents' resource counts therefore requires belief tracking, with "accumulation of error" — [Piszczek 2025](https://theses.liacs.nl/pdf/2024-2025-PiszczekWWiktor.pdf)

### Inferences
- **Trading is the least-solved component.** Except for the Edinburgh POMCP and STAC work, almost every agent disables player trades. The Cicero-style combination of search plus language that the Leiden thesis attempted is the obvious template.
- **Two hand-holds for RL.** Dice stochasticity has high variance, so strength measurement needs thousands of games. However, compute is cheap per game in fast engines, and the game is not zero-sum adversarial in the poker sense.

### Gaps
- I found no formal game-theoretic analysis of Catan kingmaking, or of solution concepts beyond max^n or paranoid search, in the sources I reached.

## 4. What datasets of human Catan games exist?

### Takeaway
There is no large public human Catan game dataset. The known human corpora are tiny: Edinburgh STAC/JSettlers, about 60 games used by Dobre and Lascarides. Colonist.io exposes no API or data dump. Imitation learning from strong humans currently requires scraping, or partnering with Colonist.

### Cited Findings
- Dobre and Lascarides used a corpus of **60 human games** with mixed skill. An omniscient server had collected them (Afantenos et al. 2012, STAC). They stress they had "only 60 games rather than millions" — [AIIDE 2018](https://cdn.aaai.org/ojs/13014/13014-52-16531-1-2-20201228.pdf)
- A 2017 AAAI symposium paper pretrains on synthetic agent games and then transfers to human data, noting that large amounts of human expert data may not exist for Catan — [AAAISS-2017, Dobre/Lascarides](https://sorinMD.github.io/files/papers/AAAISS-2017.pdf)
- JSettlers2 can optionally save completed game results to a DB (`jsettlers.db.save.games`). This is results and stats, not necessarily full move logs, per the README — [JSettlers2](https://github.com/jdmonin/JSettlers2)
- Colonist has no API for game state. The Leiden author had to screen-scrape the board using computer vision, although the history log is an HTML element. They also fine-tuned an LLM on chat "from online catan games on Colonist", source not specified — [Piszczek 2025](https://theses.liacs.nl/pdf/2024-2025-PiszczekWWiktor.pdf)
- A colonist-agent blog notes the "lack of APIs to get the state of the game" — [Alpha catan blog](https://lcmchris.github.io/posts/alpha_catan)
- Catanatron can generate arbitrary synthetic bot-play datasets as JSON or CSV, but these are not human — [GitHub](https://github.com/bcollazo/catanatron); [blog](https://medium.com/@bcollazo2010/5-ways-not-to-build-a-catan-ai-e01bc491af17)
- CatanBench stores every LLM prompt, response and reasoning trace with move-by-move replays. This is an LLM-play corpus, not a human one — [CatanBench](https://github.com/SoumilRathi/catanbench)
- A Hugging Face "c2c ai vs ai" negotiation-games dataset appeared in search. I did not verify whether it is Catan-specific — [HF](https://huggingface.co/datasets/negotiation-games/c2c-ai-vs-ai)

### Inferences
- **Large-scale human imitation data is an open gap.** The most realistic sources are scraping Colonist replays or history logs, or a data partnership with Colonist. Colonist ranked play is high-volume, and its Elo would allow filtering for expert games.

### Gaps
- I could not confirm whether Colonist has ever released game logs or offers a replay export.
- I could not confirm whether the STAC corpus is publicly downloadable today.
- I found no Kaggle or Hugging Face human Catan dataset.

## 5. What simulators exist, and how fast are they?

### Takeaway
Catanatron (Python, with a Gymnasium env) is the dominant open simulator in 2025–26. It is used by HexMachina, CatanBench, the Leiden thesis, and hobby RL. Its speed is described as "thousands of games in the order of seconds" for random players. Other options:
- JSettlers2 (Java, client-server, human-playable)
- Rust engines such as jaime-catan, built for AlphaZero throughput
- assorted Python RL environments, such as settlers_of_catan_RL and kvombatkere/Catan-AI

### Cited Findings
- Catanatron README: "thousands of games in the order of seconds", a Gymnasium env `catanatron/Catanatron-v0` with `valid_actions` in `info`, and a dataset-generation CLI — [GitHub](https://github.com/bcollazo/catanatron)
- Catanatron blog — [blog](https://medium.com/@bcollazo2010/5-ways-not-to-build-a-catan-ai-e01bc491af17)
  - Games originally took about 10 s each because of `copy.deepcopy`.
  - After a refactor to a dict-of-primitives state, games run at "millisecond speeds".
  - Profiling shows about 50% of time in move generation and about 50% in state mutation.
  - Search players are much slower: MCTS took about 3 s per 100 playouts.
- A Catanatron leaf evaluation takes about 1 ms on the thesis hardware, and max^n with 10k leaves takes up to about 10–20 s per move — [Piszczek 2025](https://theses.liacs.nl/pdf/2024-2025-PiszczekWWiktor.pdf)
- jaime-catan is a Rust and Burn engine and trainer — [GitHub](https://github.com/Jaime888888/jaime-catan)
  - Self-play workers run in parallel on CPU, with batched GPU inference.
  - Defaults are 256 games per iteration and 576 simulations per move, at about 95 s per iteration on an H100.
  - Raw games per second are not reported.
- JSettlers2 is a Java server and client with robot players, practice games against bots, and 7 robots started by default — [GitHub](https://github.com/jdmonin/JSettlers2)
- settlers_of_catan_RL is a Python PPO environment that Aggarwal found tightly coupled and hard to train on — [DeepWiki](https://deepwiki.com/henrycharlesworth/settlers_of_catan_RL); [Aggarwal](https://research.aniaggarwal.com/catan-rl.pdf)
- kvombatkere/Catan-AI is a Python environment for RL and MCTS — [DeepWiki](https://deepwiki.com/kvombatkere/Catan-AI)

### Inferences
- **Python speed limits search-based self-play.** Random-play Catanatron games take milliseconds, which is fine for value-function RL. Search-based self-play in pure Python, though, is about 3 orders of magnitude slower per move. That is likely why the AlphaZero-style attempts in 2026 moved to Rust.

### Gaps
- I found no rigorous games-per-second benchmark across simulators, for example random-play throughput on matched hardware. Exact Catanatron figures would need to be measured locally, for example with `catanatron-play --num=1000` and timing.
- JSettlers2's headless bot-vs-bot throughput is undocumented in the sources reached.
