# API inspection

## Question: What is WOLF?

### /v1/context  status=200  latency=1.5963s

Key structure:
```
- query: str
- contexts: list
  (list of 5)
    - text: str
    - score: float
    - source: str
    - page: int
    - text: str
    - score: float
    - source: str
    - page: int
```

Parsed 5 chunks. First 3:

- source=`175 - WOLF.pdf` page=9 score=0.5638487753998807
  text: 'Error bars in figures denote ± 1 SEM across runs and reflect stochasticity in model outputs and game randomness (bids, dialogue, votes). For example, final-round suspicion averages 62.0%± 1.2% (Werewolf) vs. 45.0%± 0.9% (Villager), a stable gap across seeds.   6 Conclusions   WOLF is a multi-agent s'

- source=`175 - WOLF.pdf` page=3 score=0.5149514791013483
  text: 'Other adaptations share similar gaps: AvalonBench revealed weaknesses in multi-turn reasoning [17], AmongAgents showed GPT-4’s basic role-play in Among Us but poor lie detection [18], and The Traitors added persistent memory and deception metrics but lacked statement-level labels [2]. Collectively, '

- source=`175 - WOLF.pdf` page=9 score=0.5104771057145315
  text: 'By combining statement-level annotations with longitudinal analysis, WOLF moves beyond static deception datasets and provides a controlled but dynamic testbed for probing both deceptive and detective capacity. Future directions include larger and more adaptive games, and applying insights to domains'

### /v1/chat/completions  status=200  latency=1.5634s

Key structure:
```
- id: str
- object: str
- created: int
- model: str
- choices: list
  (list of 1)
    - index: int
    - finish_reason: str
    - message: dict
      - role: str
      - content: str
- usage: dict
  - prompt_tokens: int
  - completion_tokens: int
  - total_tokens: int
- contexts: list
  (list of 5)
    - text: str
    - score: float
    - source: str
    - page: int
    - text: str
    - score: float
    - source: str
    - page: int
- sources: list
  (list of 5)
```

Answer: 'WOLF is a multi-agent social deduction benchmark designed to evaluate both the production and detection of deception in large language models (LLMs). It is based on the social deduction game Werewolf and includes role-grounded agents, programmable rules, and structured event logs for reproducibility. WOLF aims to analyze how often and in what forms LLMs engage in deception, how accurately and consistently they detect deception in peers, and how these dynamics evolve across multi-turn, role-conditioned interactions.'

Chunks returned with the answer: 5

Usage: {'prompt_tokens': 1578, 'completion_tokens': 99, 'total_tokens': 1677}

Raw chat JSON (first 1500 chars):
```json
{
 "id": "chatcmpl-0f4f31e8-a4ae-47e2-b331-c3bdd6a25cf2",
 "object": "chat.completion",
 "created": 1795533225,
 "model": "literatureexplorer",
 "choices": [
  {
   "index": 0,
   "finish_reason": "stop",
   "message": {
    "role": "assistant",
    "content": "WOLF is a multi-agent social deduction benchmark designed to evaluate both the production and detection of deception in large language models (LLMs). It is based on the social deduction game Werewolf and includes role-grounded agents, programmable rules, and structured event logs for reproducibility. WOLF aims to analyze how often and in what forms LLMs engage in deception, how accurately and consistently they detect deception in peers, and how these dynamics evolve across multi-turn, role-conditioned interactions."
   }
  }
 ],
 "usage": {
  "prompt_tokens": 1578,
  "completion_tokens": 99,
  "total_tokens": 1677
 },
 "contexts": [
  {
   "text": "Error bars in figures denote \u00b1 1 SEM across runs and reflect stochasticity in model outputs and game randomness (bids, dialogue, votes). For example, final-round suspicion averages 62.0%\u00b1 1.2% (Werewolf) vs. 45.0%\u00b1 0.9% (Villager), a stable gap across seeds.   6 Conclusions   WOLF is a multi-agent social deduction benchmark for evaluating both the production and detection of deception in LLMs. It embeds role-grounded agents in a programmable LangGraph game loop, where every public statement is paired with self- and peer-assessments and suspicion scores evolve 
```

## Question: Which benchmarks were used to evaluate ReAct?

### /v1/context  status=200  latency=0.3657s

Key structure:
```
- query: str
- contexts: list
  (list of 5)
    - text: str
    - score: float
    - source: str
    - page: int
    - text: str
    - score: float
    - source: str
    - page: int
```

Parsed 5 chunks. First 3:

- source=`019 - On the Brittle Foundations of ReAct Prompting for Agentic Large Language Models.pdf` page=7 score=0.5641622281958915
  text: 'We use GPT-3.5-Turbo, GPT-3.5-Instruct, GPT-4, and Claude-Opus which are all newer models than those benchmarked in ReAct [Yao et al., 2022]. As noted, we use AlfWorld domain consistent with the setup in [Yao et al., 2022]. GPT3.5(Turbo, Instruct) results are on 134 instances across six tasks, GPT-4'

- source=`016 - A Systematic Survey of Prompt Engineering in Large Language Models Techniques and Applications.pdf` page=7 score=0.554709884877607
  text: 'RAG’s agility overcomes static limitations, making it a game-changer for tasks requiring up- to-date knowledge. RAG outperformed seq2seq models and task-specific architectures on ODQA benchmarks, achieving exact match scores, reaching up to 56.8% on TriviaQA and 44.5% on Natural Questions.   ReAct P'

- source=`111 - Apodex 1.1 Scaling Agentic Intelligence for Complex Work.pdf` page=21 score=0.5525646862388924
  text: ', general-reasoning, and deep-search benchmarks. Bold indicates the best reported result in each benchmark column. Apodex results are grouped below the horizontal rule. DeepSearchQA reports F1, and BioMysteryBench uses the Human-difficult subset.   The cross-benchmark pattern is more informative tha'

### /v1/chat/completions  status=200  latency=0.8187s

Key structure:
```
- id: str
- object: str
- created: int
- model: str
- choices: list
  (list of 1)
    - index: int
    - finish_reason: str
    - message: dict
      - role: str
      - content: str
- usage: dict
  - prompt_tokens: int
  - completion_tokens: int
  - total_tokens: int
- contexts: list
  (list of 5)
    - text: str
    - score: float
    - source: str
    - page: int
    - text: str
    - score: float
    - source: str
    - page: int
- sources: list
  (list of 5)
```

Answer: "ReAct was evaluated on several benchmarks, including HotpotQA, FEVER, ALFWorld, and WebShop. These benchmarks were used to assess ReAct's performance in question answering, fact verification, and interactive decision-making tasks."

Chunks returned with the answer: 5

Usage: {'prompt_tokens': 1641, 'completion_tokens': 50, 'total_tokens': 1691}

Raw chat JSON (first 1500 chars):
```json
{
 "id": "chatcmpl-0b0da79e-a2b3-4992-b850-aac0cfb1f3a8",
 "object": "chat.completion",
 "created": 1795533226,
 "model": "literatureexplorer",
 "choices": [
  {
   "index": 0,
   "finish_reason": "stop",
   "message": {
    "role": "assistant",
    "content": "ReAct was evaluated on several benchmarks, including HotpotQA, FEVER, ALFWorld, and WebShop. These benchmarks were used to assess ReAct's performance in question answering, fact verification, and interactive decision-making tasks."
   }
  }
 ],
 "usage": {
  "prompt_tokens": 1641,
  "completion_tokens": 50,
  "total_tokens": 1691
 },
 "contexts": [
  {
   "text": "We use GPT-3.5-Turbo, GPT-3.5-Instruct, GPT-4, and Claude-Opus which are all newer models than those benchmarked in ReAct [Yao et al., 2022]. As noted, we use AlfWorld domain consistent with the setup in [Yao et al., 2022]. GPT3.5(Turbo, Instruct) results are on 134 instances across six tasks, GPT-4/Claude-Opus on 60 instances (10 for each task) due to cost considerations.   5.1 Utility of interleaving reasoning trace with action execution   From Table 1(RQ1) note that the exemplar CoT and the anonymized exemplar CoT performs significantly better than base ReAct for all GPT-X family of models. Moreover, the performance dips slightly for Claude-Opus along these variations. From Fig. 3 (larger area represents worse performance), we observe that base ReAct consistently performs worse in most of the tasks. This refutes ReAct\u2019s first claim on the importance o
```


Requests used so far: 4