# Clash Royale AI bots that reached high or top ladder ranks: who built them and how they were trained

Research date: 2026-11-24. About 18 searches and fetches. Every claim below is dated. I label each one as verified fact, creator claim or rumour.

## Which bots have claimed or shown top-ladder results (names, dates, ranks, verification)?

### Takeaway
The most important recent case is "Clasher", an account that players said was AI-controlled and that reached #1 in global Ranked (formerly Path of Legends) in November 2026. Supercell then warned against AI cheating (20 Nov 2026) and said it had caught and hired the creator of "the AI cheating tool" (21 Nov 2026). The account's AI status, its rating and the link to the hired creator are all unconfirmed. No technical details of the Clasher bot have been published. Among open projects, only FirstLight_CR claims a high ladder result ("Hall of Fame" with a Hog 2.6 specialist model), and that claim is unverified. The other documented bots are far lower: academic agents struggle against the built-in AI, and an LLM agent reached about 1,000 trophies.

### Cited Findings
**"Clasher": rumoured AI account at #1 in Ranked (November 2026)**
- 10 Nov 2026: the Russian Telegram channel "Мир Supercell" (Supercell World) posted that the world #1 in Ranked, "Clasher", is controlled by an AI bot. It said this was "widely discussed" based on replays and linked a Bilibili replay-analysis video. It gave no rating, deck, creator or technical detail. Some commenters pointed out that Supercell sometimes renames accounts whose names contain banned terms, so the generic name proves nothing. Others claimed, without evidence, that the account had been banned. — [tvgram.ru mirror of Мир Supercell #16571](https://tvgram.ru/mir_supercell/16571)
- A YouTube Short ("Is The #1 Player In Clash Royale An AI Bot?!") says the bot reached top 1 global in Ranked at a rating of 2936, ahead of pros such as SK Dominik. I found no other source for the 2936 figure. — [YouTube Short 0geed3lqLr0](https://www.youtube.com/shorts/0geed3lqLr0); related Short "The #1 Clash Royale player is an AI" — [YouTube Short 84sOWZXlLw0](https://www.youtube.com/shorts/84sOWZXlLw0); Portuguese video "A IA QUE TOMOU O TOP 1 DO CLASH ROYALE" (I could not get its metadata) — [YouTube znDIBXgqa_Y](https://www.youtube.com/watch?v=znDIBXgqa_Y)
- 20 Nov 2026: Supercell posted on X that using AI or third-party tools to cheat is a "royal crime" and that offenders would be removed from the Arena. — [Dexerto, 21 Nov 2026](https://www.dexerto.com/gaming/clash-royale-recruits-creator-of-ai-cheating-tool-to-help-catch-cheaters-3430356/)
- 21 Nov 2026: the official Clash Royale X account said "The creator of the AI cheating tool has been caught" and that he "agreed, entirely of his own free will, to join forces with the Clash Royale team", building "new technology to outlaw this behaviour". The creator was not named. Supercell did not confirm that he ran Clasher. — [Dexerto](https://www.dexerto.com/gaming/clash-royale-recruits-creator-of-ai-cheating-tool-to-help-catch-cheaters-3430356/); [Dexerto on X](https://x.com/Dexerto/status/2124533367630635203); [GameRiv](https://gameriv.com/clash-royale-catches-ai-cheat-creator-recruits-him-to-help-develop-new-anti-cheat-system/)
- The Daily Game News (22 Nov 2026) adds that Supercell already uses automated detection, human moderation and regular checks of leaderboard and competitive players. It says no timeline has been given for the new anti-cheat technology. — [TDGN](https://thedailygame.news/story/2026-11-22-clash-royale-hires-the-creator-of-its-most-advanced-ai-cheating-tool-to--8123d19d)
- Current trackers show human players at the top of Ranked (for example "Hermesias jr", then Hypno ❤️ KJ and Hypno ❤️ Crona on royaletracker.gg). These may be stale, or may reflect a removal of Clasher. — [royaletracker.gg](https://royaletracker.gg/leaderboards/ranked/players)
- Possible name collision: an open-source Clash Royale simulator and bot project is also called "Clasher" (repo samdickson22/clash-simulator, package `src/clasher/`). Its README says its results "do not establish official-client strength" and that automating the official client violates Supercell's ToS. Nothing links it to the ladder account. — [GitHub samdickson22/clash-simulator](https://github.com/samdickson22/clash-simulator)

**FirstLight_CR (GitHub user Jaasssoooonnnnn, 2026): "Hall of Fame" claim**
- The README says the author used the Hog 2.6 specialist checkpoint to reach "Hall of Fame" and links a video of the push. It gives no rank or rating. The repo has about 389 stars and 104 forks, far more than any other project found. — [GitHub FirstLight_CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR)
- ClashMaster (rajerthat1) appears to come from the same codebase, with the same Hog 2.6 specialist, IL and PPO, engine clusters and Null's Royale/MuMu setup. It says it is "targeting Ultimate Champion on the main ladder" and reports no ranks it has actually reached. — [GitHub ClashMaster](https://github.com/rajerthat1/ClashMaster)

**ClashAI (vegetableleaf, fork bean-lin; status dated 2026-10-04)**
- Claims live, unattended play on the trophy ladder with an X-Bow "icebow" deck. It gives no trophy or rank figures. — [GitHub bean-lin/ClashAI](https://github.com/bean-lin/ClashAI)

**Lower-level documented bots**
- Claude Royale (houseworthe, Dec 2025): an LLM agent built on Claude Code that reached 1,000+ trophies (Arena 5) while streaming on Twitch. — [GitHub claude-royale](https://github.com/houseworthe/claude-royale)
- KataCR (Xi'an Jiaotong University; ICIRA 2024, arXiv April 2025): its best model won 10% against the built-in AI. — [arXiv 2504.04783](https://arxiv.org/html/2504.04783v1)
- An undated, anonymously authored write-up (based on YouTube video ELmOfnD7AMs) claims an imitation bot that "beats pros" with >90% "effectiveness". It gives no rank. — [VortexGaming post](https://vortexgaming.io/en/postdetail/557446)

### Inferences
- The only claim of a top-of-ladder bot (Clasher) rests on community replay analysis plus Supercell's indirect admission that an advanced AI cheat tool existed. It is plausible but not verified that an AI reached #1. The Telegram post (10 Nov) came before Supercell's statements (20–21 Nov), which suggests they were a reaction to the Clasher uproar, as TDGN says.
- The strongest open-source lineage (FirstLight_CR and its forks; ClashAI) shares one recipe: imitation learning on large pro-replay corpora, replayed through a real or near-real engine, then PPO self-play fine-tuning. The live bot reads game memory rather than relying only on pixels. If Clasher used anything similar, this is the most likely template, but that is speculation.

### Gaps
- No public identity, method, deck, game count or verified rating for Clasher. I could not confirm whether it was banned. The Bilibili analysis video was not retrieved.
- The "Hall of Fame" rating for FirstLight_CR and the date of that push are unverified. I did not watch the linked video.
- I found no RoyaleAPI or Supercell leaderboard snapshot that shows Clasher at #1.

## How were they trained (data, architecture, RL algorithm, simulator, perception, timing, deck)?

### Takeaway
There are two technical families. (1) Hobbyist systems for the live client, which are the strongest: behaviour cloning on hundreds of thousands of RoyaleAPI/Hugging Face pro replays, re-simulated in an offline copy of the real engine (the "Null's Royale" private-server APK) or in a reimplementation (RoyaleSim). These are then fine-tuned with PPO against opponent leagues, kept close to the IL policy by a KL constraint, and run on the live client through emulator taps, using memory reads or YOLO perception. (2) Academic systems: an offline Decision Transformer/StARformer on YOLO-perceived screens, oracle-planner distillation, and the SEAT deep-RL model. These are much weaker or were evaluated only in simulation.

### Cited Findings
**FirstLight_CR (2026)** — [GitHub](https://github.com/Jaasssoooonnnnn/FirstLight_CR)
- Data: Hugging Face dataset `VanguardX101/IL_Replay`, with 252,238 replays and 17,836,160 actions in Parquet. The replays are reconstructed in the native engine to produce observation/action sequences.
- Simulator: a native battle environment built by injecting a probe into the Null's Royale 15.535.13 (arm64) APK. It runs headless or rendered on MuMu Player (Android 12, rooted), supports 122 cards and has Python `reset`/`step`. "Engine clusters" on Linux AVDs are used for distributed collection.
- Model: a "V4" actor-critic with card features, entity relations, spatial features and recurrent memory. The same model and inputs are used for training, evaluation and inference.
- RL: PPO self-play with matchmaking, opponent pools, resident simulation and distributed collection. No hyperparameters or reward are published. The checkpoints are IL (step 29,396), "General" (cross-deck, step 460) and a Hog 2.6 specialist.
- Timing: the newer "Everlight" model (`yes-delay` branch) models the real game's deploy delay, where a card takes effect 20 ticks (about 1 s) after it is played.

**ClashAI (vegetableleaf / bean-lin, Aug–Oct 2026)** — [GitHub](https://github.com/bean-lin/ClashAI)
- Data: 14,818 pro recordings (14,661 unique replays, 4,283 decks) from RoyaleAPI and Hugging Face. Re-driven through the real engine in a headless Android emulator sandbox, they give a dataset of 3,517,863 rows (`gen_v3.1a`).
- Architecture ("GenModel"): a transformer over entity tokens plus spatial patch tokens. Its heads are a play/wait gate, a card pointer over the 4-card hand, a full-resolution cell head conditioned on the card, a "wait for card X" action and a value head. Card-identity inputs let one network play any deck.
- RL: PPO starting from the IL model, with GAE, per-tick discounting, critic warm-up (155 updates), a league of opponent decks and a KL leash to the IL policy. The README says a KL-free run degenerated. RL runs in the third-party RoyaleSim 0.1.13 / RoyaleGym 0.1.15.
- Live play: reads game state from memory (read-only) and senses the hero button from pixels. The older pipeline used screen reading plus YOLO. Actions are two Android taps (slot, then cell), sampled at temperature 0.35, with a 26-tick latency look-ahead. The README says it reacts about 1.3 s late to Goblin Barrel. It uses public information only, estimating opponent elixir from a public-event counter.
- Results: in simulation the best RL policy is +3.0 pp over gen_v1 (95% CI −0.3 to +6.4). It uses Rocket on about 1.0% of plays versus about 5.8% for pros.

**Clasher simulator (samdickson22, Sep–Oct 2026)** — [GitHub](https://github.com/samdickson22/clash-simulator)
- A Python reference engine plus a Rust/PyO3 core, with a 75.66× speedup measured on complete calls. Fidelity was measured against 577 recordings from the native 15.535 client: after calibration, 72.3%/74.5% (train/val) of units fall within a quarter tile and 80.5%/81.1% match HP exactly. RoyaleSim scores 78.8% under 15.535 rules, which may not be a like-for-like comparison.
- The best bot is a search player, K4S-st. It samples hidden state from public history and adds the top proposals of a learned student as candidates. It scores 0.901 [0.885, 0.916] against a fixed pool in RoyaleSim. The README notes that lower IL loss or faster search does not by itself give a stronger policy.

**KataCR, academic (Wu, Wan, Wang, Wan, Lan; Xi'an Jiaotong Univ.; ICIRA 2024, arXiv 2504.04783, Apr 2025)** — [arXiv](https://arxiv.org/html/2504.04783v1)
- Data: 105 hand-collected expert episodes against the built-in AI rated 8000, with fixed decks. This gives 113,981 frames, of which only 4.01% contain actions.
- Perception: self-trained YOLOv5/YOLOv8 detectors (150 classes). The best is YOLOv8-l ×3 at mAP 68.8, running at 23 FPS on an RTX 4090. Detection was trained on a generative sprite-composite dataset (4,654 slices) and validated on 6,939 hand-labelled frames.
- State is an 18×32×15 grid plus hand-card and elixir features. The action is (card index, x, y). The model is an offline StARformer/Decision Transformer with delayed action prediction and resampling to handle sparse actions.
- Reward: tower HP and destruction (king towers weighted 3×), ±0.1 for king-tower activation, and −0.05/s for elixir overflow.
- Latency is about 120 ms for decisions and 240 ms for perception. The best win rate against the built-in AI is 10%.

**Oracle-planner imitation (Boney, Ilin, Kannala, Seppänen; arXiv 2012.12186, Dec 2020)** — [arXiv](https://arxiv.org/abs/2012.12186)
- A full-information planner uses fixed-depth tree search with decoupled Thompson sampling. Naive MCTS did poorly in Clash Royale's combinatorial action space. The planner is distilled into an imperfect-information follower by imitation, after "a few hundred battles". Co-author Jarno Seppänen was Supercell's ML lead (he gave a 2018 talk on Clash Royale ML for monetisation). — [PocketGamer.biz](https://www.pocketgamer.biz/news/68576/supercells-jarno-seppnen-on-how-clash-royale-uses-machine-learning-automate-monetization/)
- A search snippet said a Clash Royale paper used behavioural cloning on "76 million frames of human replay data", but I could not confirm which paper (the arXiv abstract does not mention it). — [search result pointing to arXiv 2012.12186](https://arxiv.org/pdf/2012.12186)

**SEAT (Liu et al., IJCAI 2019)**: "Playing Card-Based RTS Games with Deep Reinforcement Learning". It has a Selection part (card choice) and an Attention part (placement), learned from scratch with deep RL. — [IJCAI 2019](https://www.ijcai.org/proceedings/2019/631)

**Other papers:** "When to Switch, Not Just What: Transition Quality Prediction in Clash Royale" (arXiv 2605.21868, 2026). I have only the title. — [arXiv](https://arxiv.org/pdf/2605.21868)

**Supercell's own bot:** since the Oct 2023 update, Training Camp is played against a "skilled bot". Supercell has not published its method. — [Supercell release notes](https://supercell.com/en/games/clashroyale/blog/release-notes/app-store-update-october-23-2023/)

**Hobby and other pipelines**
- Claude Royale (Dec 2025): a Claude Code "Commander" plus 3 parallel Player sub-agents per match. They play from BlueStacks screenshots, with cliclick taps and about 7 s per decision, staggered so a card lands every 2–3 s. The deck is Giant/Wizard beatdown, with an auto-opener at 5 s and 8 s. — [GitHub](https://github.com/houseworthe/claude-royale)
- An imitation bot from video (anonymous, undated) used a "vulnerability" in RoyaleAPI to pull top-player matches, building a card-placement distribution from 40,000+ matches. It also scraped YouTube, Twitch and TikTok (23,000 files, about 40 GB), extended an open-source engine, and used a CNN unit detector. Redesigning the X/Y placement output raised its "effectiveness" from 6% to >90%. It trained on a borrowed 64-core machine with a GPU. All of these are creator claims. — [VortexGaming](https://vortexgaming.io/en/postdetail/557446)
- Other repos: clash-ai (scrcpy on a real phone, YOLO11s/TensorRT at 8.5 ms, F1 0.939, ByteTrack, RL on friendly battles) — [GitHub](https://github.com/sacha9214/clash-ai); PPO with separate card/tile agents — [GitHub Jaso1024](https://github.com/Jaso1024/Real-Time-Strategy-RL-Clash-Royale); a KataCR-derived dual-YOLO expert-extraction pipeline — [GitHub Keschler/cr-bot](https://github.com/Keschler/cr-bot); NaN Recipes 2021 blog — [nanrecip.es](https://nanrecip.es/2021/building-a-game-ai-for-clash-royale/)

### Inferences
- The key ingredient is consistent across the strongest projects. Pro-replay imitation at scale (hundreds of thousands of replays, tens of millions of actions) is re-simulated in a high-fidelity engine so that observations match what the bot will see live. RL is then a modest, KL-regularised fine-tune rather than pure self-play from scratch. The creators say this directly: ClashAI attributes its improvement to re-driving replays through the real engine, and both ClashAI and the Clasher simulator note that pure RL or lower loss alone did not help.
- Pixel-only, offline-RL academic pipelines with about 100 episodes are far weaker. Data scale and engine fidelity, not algorithm novelty, seem to drive ladder strength.
- Reading game memory on the live client probably also makes these bots detectable, which bears on Supercell's anti-cheat plans.

### Gaps
- No project published compute (GPU-hours), total self-play game counts or wall-clock training time. FirstLight_CR's training-history document was not read.
- I found no reward design for the PPO stages of FirstLight_CR or ClashAI.
- The provenance of the `VanguardX101/IL_Replay` dataset and how the replays were scraped are unknown.

## ToS, Supercell response and credibility

### Takeaway
Automating the official client violates Supercell's ToS. One project (the Clasher simulator) says so explicitly. Supercell responded publicly in November 2026 with a ban warning and by hiring an AI-cheat creator. The top-ladder claims are credible only as "an AI cheat tool existed and was strong enough for Supercell to respond". The specific rank and identity claims remain unverified.

### Cited Findings
- The Clasher simulator README says automating the official client violates Supercell's ToS. — [GitHub](https://github.com/samdickson22/clash-simulator)
- Both FirstLight_CR and ClashAI say they are not affiliated with Supercell. FirstLight_CR runs against an offline private-server APK that the user must supply. ClashAI plays the live ladder but uses only public information and never taps the Shop. — [FirstLight_CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR); [ClashAI](https://github.com/bean-lin/ClashAI)
- Supercell's statements of 20 and 21 Nov 2026 are covered above. — [Dexerto](https://www.dexerto.com/gaming/clash-royale-recruits-creator-of-ai-cheating-tool-to-help-catch-cheaters-3430356/)

### Inferences
- Credibility ranking: (1) Supercell's own admission of an advanced AI cheat tool is credible. (2) Clasher at #1 is likely true as a leaderboard fact, but its AI attribution comes from community replay analysis. (3) The 2936 rating rests on a single YouTube Short. (4) FirstLight_CR's "Hall of Fame" is the creator's claim, with a video. (5) Anonymous claims to "beat pros" are unverified.

### Gaps
- Supercell has published no statement on the detection method, ban counts or whether Clasher was banned.
- I found no Reddit or Hacker News thread with first-hand technical claims from the Clasher operator.
