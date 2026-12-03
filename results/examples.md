# Worst cases per metric (use 1-2 as concrete examples in the report)


## Lowest faithfulness

### G013 (deep_detail, new (2025+)) faithfulness = 0.00
- **Question:** In the evaluation of RedAgent, how many jailbreak strategies were collected to guide the generation of jailbreak prompts, and from how many different studies were they sourced?
- **Reference:** The evaluation collected 40 mainstream jailbreak strategies sourced from 7 different studies ([11], [15], [28], [50], [51], [52], [53]).
- **Expected paper:** ['RedAgent: An Autonomous Agent for Context-aware Red Teaming of LLM Jailbreaks']
- **Retrieved (top 3):** [118 - RedAgent.pdf] 'To improve the scalability and flexibility of red team knowledge, we propose to abstract numerous jail- break prompts into jailbreak strategies. These strategies serve as flexible generation condition' || [118 - RedAgent.pdf] 'These conditions are added as suffixes to the strategy description to guide the generation process. By employing this abstract-then-generate approach, the system can flexibly adapt to new contexts by ' || [118 - RedAgent.pdf] 'An example of the search process of retrieval LLM to obtain context- specific jailbreak strategies.   Specifically, RedAgent begins by probing the target LLM to understand its operational environment.'
- **Answer:** I don't know.
- **Likely cause (fill in):** indexing / retrieval / generation

### G022 (paraphrase, new (2025+)) faithfulness = 0.00
- **Question:** In the research regarding efficient multi-agent systems, how many programming tasks are used to check how well models can write code?
- **Reference:** The research uses 164 programming problems to evaluate code-generation capabilities. These problems were manually written to prevent them from being part of the training data.
- **Expected paper:** ['Stop Wasting Your Tokens: Towards Efficient Runtime Multi-Agent Systems']
- **Retrieved (top 3):** [148 - Terminal-Bench Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces.pdf] 'MLGym-Bench (Nathani et al., 2025) 13 open-ended ML research tasks for agents (hypothesis, training, analysis).   ReplicationBench (Ye et al., 2025) End-to-end replication of peer-reviewed astrophysic' || [143 - AstaBench Rigorous Benchmarking of AI Agents with a Scientific Research Suite.pdf] 'ScholarQA-CS2 tests an agent’s ability to answer long-form scientific questions. ArxivDIGESTables-Clean (Newman et al., 2024) tests an agent’s ability to create a literature review table. SUPER-Expert' || [102 - A Survey of Vibe Coding with Large Language Models.pdf] 'Multi-agent systems are examined covering agent profiling, communication protocols, and collaborative workflows across complex task-solving scenarios [232, 233]. Agent capabilities are addressed throu'
- **Answer:** I don't know.
- **Likely cause (fill in):** indexing / retrieval / generation

### G042 (deep_detail, new (2025+)) faithfulness = 0.00
- **Question:** In the R-WoM framework's evaluation of next-state identification, how are negative samples for the (oi, ai, oi+1) triplets created?
- **Reference:** Negative samples are created by selecting the most lexically similar observation from within the same trajectory. This lexical analysis is performed using the Python library difflib3.
- **Expected paper:** ['R-WoM: Retrieval-augmented World Model For Computer-use Agents']
- **Retrieved (top 3):** [031 - R-WoM Retrieval-augmented World Model For Computer-use Agents.pdf] '• RQ4: Whether R-WoM can be extended to scenarios where existing tutorials are scarce?   5.1 SETUP   We evaluate R-WoM against three baselines:   • Vanilla: The vanilla approach is adapted from the of' || [031 - R-WoM Retrieval-augmented World Model For Computer-use Agents.pdf] 'Given the task objective and current observation, relevant docu- mentation and tutorials are retrieved and reranked to form the grounding evidence set. This evidence is used to condition the world mod' || [031 - R-WoM Retrieval-augmented World Model For Computer-use Agents.pdf] 'Additional ablations on this   reward design are provided in Appendix A.6.   (t∗i , a ∗ i ) = arg max   (t (j) i ,a   (j) i )∈Ac   [ fw ( R(τ̂   (j) i , g, E)   )] (11)   As is shown in Equation 11, e'
- **Answer:** I don't know.
- **Likely cause (fill in):** indexing / retrieval / generation


## Lowest answer_relevancy

### P01 (paraphrase, classic (<=2023)) answer_relevancy = 0.00
- **Question:** There is a search method where a language model first writes a made-up answer, and that fake text is then used to look up real documents. Why can this work without any labelled training data?
- **Reference:** This is HyDE. The generated hypothetical document captures relevance patterns even if it contains false details; an unsupervised contrastive encoder embeds it, and the encoder's dense bottleneck filters out the incorrect details, so the nearest real documents in the corpus are retrieved. No relevance labels are needed.
- **Expected paper:** ['Precise Zero-Shot Dense Retrieval without Relevance Labels']
- **Retrieved (top 3):** [125 - Autodata An agentic data scientist to create high quality synthetic data.pdf] 'Synthetic data has become a central ingredient in post-training language models, especially as human-written supervision becomes expensive, scarce, or insufficiently chal- lenging. Self-Instruct (Wang' || [028 - Precise Zero-Shot Dense Retrieval without Relevance Labels.pdf] 'In this paper, therefore, we study the problem of building effective dense retrieval systems without relevance labels. Similar to Izacard et al. (2021), we also do not assume access to the test time c' || [039 - Precise Zero-Shot Dense Retrieval without Relevance Labels.pdf] 'In this paper, therefore, we study the problem of building effective dense retrieval systems without relevance labels. Similar to Izacard et al. (2021), we also do not assume access to the test time c'
- **Answer:** The context does not provide specific information about a search method where a language model writes a made-up answer to look up real documents. However, it does discuss generative retrieval methods that use neural generative models as search indices, which generate document identifiers that map to real documents. These methods require special training procedures over relevance data and may need novel forms of search indices. The context also mentions that the method described in the paper uses the standard MIPS index and requires no training or training data, which might be relevant to the q
- **Likely cause (fill in):** indexing / retrieval / generation

### P02 (paraphrase, classic (<=2023)) answer_relevancy = 0.00
- **Question:** Which study put about two dozen simulated characters in a small virtual town, and what social event spread among them from a single suggestion?
- **Reference:** The Generative Agents paper (Smallville, 25 agents). Starting from one agent's intention to throw a Valentine's Day party, the agents spread invitations, made new acquaintances, asked each other on dates and coordinated to show up at the party together.
- **Expected paper:** ['Generative Agents: Interactive Simulacra of Human Behavior']
- **Retrieved (top 3):** [181 - Agentic World Modeling Foundations, Capabilities, Laws, and Beyond.pdf] 'Deal or No Deal (Lewis et al., 2017) pioneered dialogue rollouts for forward simulation of negotiation dynamics. Werewolf and Avalon games serve as concentrated testbeds for deception, trust, and beli' || [079 - Modeling Earth-Scale Human-Like Societies with One Billion Agents.pdf] 'We next investigated scaling laws in LLM-powered social simulations by varying the number of agents participating in the Trust Game, simulated by gemini-2.0-flash-001. As shown in Figure 2f, the gap i' || [107 - LLM Agents as Social Scientists A Human–AI Collaborative Platform for Social Science Automation.pdf] 'As a test case, we task S-Researcher with investigating how individual-level cultural interactions shape the macroscopic social landscape. The sole input is a natural-language research question — spec'
- **Answer:** The study that put about two dozen simulated characters in a small virtual town is not explicitly mentioned in the provided context. However, the context does describe a scenario where Sam tells Tom about his candidacy in the local election, which could be considered a social event that spreads among the characters. This event is an example of information diffusion, where information spreads from agent to agent through dialogue.
- **Likely cause (fill in):** indexing / retrieval / generation

### C03 (comparison, classic (<=2023)) answer_relevancy = 0.00
- **Question:** What do G-Eval and the 'Self-Preference Bias in LLM-as-a-Judge' paper say about biases of LLM judges?
- **Reference:** G-Eval reports that LLM-based evaluators may be biased towards LLM-generated texts. The self-preference paper proposes a metric for this bias and finds that GPT-4 shows significant self-preference, favouring outputs that are more familiar to it (lower perplexity). Both suggest LLM-judge scores should be checked rather than trusted blindly.
- **Expected paper:** ['G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment', 'Self-Preference Bias in LLM-As-A-Judge']
- **Retrieved (top 3):** [138 - Self-Preference Bias in LLM-As-A-Judge.pdf] 'Therefore, this analysis reflects how highly each LLM evaluator rates its own outputs within the given experimental setup and should not be interpreted as an indication of unjust evaluation.   LLM Bia' || [138 - Self-Preference Bias in LLM-As-A-Judge.pdf] 'In this approach, gold-standard evaluators are required to assign scores based on abstract criteria while ensuring consistency with prior evaluations, making it challenging to obtain accurate assessme' || [138 - Self-Preference Bias in LLM-As-A-Judge.pdf] 'SELF-PREFERENCE BIAS IN LLM-AS-A-JUDGE   Koki Wataoka SB Intuitions   koki.wataoka@sbintuitions.co.jp   Tsubasa Takahashi SB Intuitions   tsubasa.takahashi@sbintuitions.co.jp   Ryokan Ri SB Intuitions'
- **Answer:** The context provided does not contain information about G-Eval or its views on biases of LLM judges. However, the 'Self-Preference Bias in LLM-as-a-Judge' paper discusses the self-preference bias in LLMs, which refers to the tendency of LLMs to overestimate the quality of their own outputs. The paper introduces a novel quantitative metric to measure this bias and finds that GPT-4 exhibits a significant degree of self-preference bias. The paper also hypothesizes that LLMs may favor outputs that are more familiar to them, as indicated by lower perplexity.
- **Likely cause (fill in):** indexing / retrieval / generation


## Lowest llm_context_precision_with_reference

### N08 (numeric, classic (<=2023)) llm_context_precision_with_reference = 0.00
- **Question:** By how much did ReAct improve the success rate over imitation and reinforcement learning methods on ALFWorld and WebShop?
- **Reference:** By an absolute 34% on ALFWorld and 10% on WebShop, while being prompted with only one or two in-context examples.
- **Expected paper:** ['ReAct: Synergizing Reasoning and Acting in Language Models']
- **Retrieved (top 3):** [037 - ReAct Synergizing Reasoning and Acting in Language Models.pdf] 'Moreover, the advantage of ReAct over Act is consistent across six controlled trials, with relative performance gain ranging from 33% to 90% and averaging 62%. Qualitatively, we saw that, without any ' || [017 - ReAct Synergizing Reasoning and Acting in Language Models.pdf] 'Moreover, the advantage of ReAct over Act is consistent across six controlled trials, with relative performance gain ranging from 33% to 90% and averaging 62%. Qualitatively, we saw that, without any ' || [038 - Reflexion Language Agents with Verbal Reinforcement Learning.pdf] 'Results ReAct + Reflexion significantly outperforms ReAct by completing 130 out of 134 tasks using the simple heuristic to detect hallucinations and inefficient planning. Further, ReAct + Reflexion le'
- **Answer:** The context does not provide specific numerical improvements in success rates for ReAct over imitation and reinforcement learning methods on ALFWorld and WebShop. However, it does mention that ReAct outperforms Act on both ALFWorld and Webshop, and that it achieves an absolute 10% improvement over the previous best success rate on Webshop. For ALFWorld, the best ReAct trial achieves an average success rate of 71%, significantly outperforming the best Act (45%) and BUTLER (37%) trials. For Webshop, ReAct achieves a success rate of 40.0%, which is higher than the success rates of IL (29.1%) and 
- **Likely cause (fill in):** indexing / retrieval / generation

### C05 (comparison, 2024) llm_context_precision_with_reference = 0.00
- **Question:** What do Anthropic's 'Building effective agents' and OpenAI's 'A practical guide to building agents' recommend about how complex an agent system should be at first?
- **Reference:** Both recommend starting simple. Anthropic advises using the simplest solution (often a single LLM call or a predefined workflow) and adding agentic complexity only when it clearly improves results. OpenAI advises maximising a single agent's capabilities first and moving to multi-agent systems only when logic or tool sets become too complex.
- **Expected paper:** ['Building effective agents', 'A practical guide to building agents']
- **Retrieved (top 3):** [034 - Building effective agents.pdf] "Engineering at Anthropic   Building effective agents   We've worked with dozens of teams building LLM agents across   industries. Consistently, the most successful implementations   use simple, compos" || [033 - A practical guide to building agents.pdf] 'A practical  guide to  building agentsContents   What is an agent? 4 When should you build an agent? 5 Agent design foundations 7 Guardrails 24 Conclusion 32   2 Practical guide to building agentsIntr' || [034 - Building effective agents.pdf] 'Prioritize transparency by explicitly showing the agent’s planning steps.   3. Carefully craft your agent-computer interface (ACI) through thorough tool   documentation and testing.   Frameworks can h'
- **Answer:** Both Anthropic's 'Building effective agents' and OpenAI's 'A practical guide to building agents' recommend starting with simple, composable patterns rather than complex frameworks. They emphasize the importance of simplicity in agent design and suggest beginning with simple prompts and optimizing them with comprehensive evaluation before adding multi-step agentic systems. The guides advocate for an iterative approach, starting small, validating with real users, and growing capabilities over time. This approach ensures that the agent system is built to meet specific needs and improves outcomes 
- **Likely cause (fill in):** indexing / retrieval / generation

### G003 (paraphrase, 2024) llm_context_precision_with_reference = 0.00
- **Question:** In the Agent Hospital system, how do the virtual physicians study extra medical information without just relying on their internal memory?
- **Reference:** To prevent the agents from simply learning through parametric knowledge, the system uses LLMs to turn medical documents into multiple-choice questions. This ensures the study material matches the same format as the patient questions found in their case collection.
- **Expected paper:** ['Agent Hospital: A Simulacrum of Hospital with Evolvable Medical Agents']
- **Retrieved (top 3):** [077 - Agent Hospital A Simulacrum of Hospital with Evolvable Medical Agents.pdf] 'For example, Smallville5, which is a sandbox game world where 25 agents live and work, has demonstrated that human behaviors can be simulated by agents. These agents are able to plan their days, go to' || [077 - Agent Hospital A Simulacrum of Hospital with Evolvable Medical Agents.pdf] 'Agent Hospital: A Simulacrum of Hospital with Evolvable Medical Agents Junkai Li1, 2, Yunghwei Lai1, 2, Weitao Li1, 2, Jingyi Ren1, 2, Meng Zhang1, Xinhui Kang1, 2, Siyu Wang1, Peng Li1, Ya-Qin Zhang1' || [077 - Agent Hospital A Simulacrum of Hospital with Evolvable Medical Agents.pdf] 'However, existing studies primarily focus on simulating open societies to verify or explore new social behavior theories63, 64, or on replicating specific workflows within predefined scenarios to enha'
- **Answer:** In the Agent Hospital system, virtual physicians study extra medical information by reading medical books in their spare time to consolidate knowledge and expertise. This is mentioned in the context on page 2.
- **Likely cause (fill in):** indexing / retrieval / generation


## Lowest context_recall

### F05 (factual, classic (<=2023)) context_recall = 0.00
- **Question:** How many guidelines are proposed in 'Guidelines for Human-AI Interaction', and how are they grouped?
- **Reference:** The paper proposes 18 guidelines, grouped by when they apply during interaction: initially, during interaction, when the system is wrong, and over time.
- **Expected paper:** ['Guidelines for Human-AI Interaction']
- **Retrieved (top 3):** [021 - Guidelines for Human-AI Interaction.pdf] 'Ethics-focused guidelines can be difcult to fully evaluate in a heuristic evaluation, and successful detection of problems may depend on who is performing the evaluation. Our results related to Guide-' || [021 - Guidelines for Human-AI Interaction.pdf] 'In this work, we synthesize over 20 years of learning in   AI design into a small set of generally applicable design guidelines for human-AI interaction. Specifcally, our contri- butions are:   • A co' || [021 - Guidelines for Human-AI Interaction.pdf] 'For over 20 years, the human-computer interaction (HCI) community has proposed principles, guidelines, and strate- gies for designing user interfaces and interaction for appli- cations employing AI in'
- **Answer:** The document proposes 18 generally applicable design guidelines for human-AI interaction. These guidelines are grouped into categories based on their focus and relevance to different aspects of human-AI interaction design. The specific grouping is not detailed in the provided context, but they are validated through multiple rounds of evaluation, including a user study with 49 design practitioners who tested the guidelines against 20 popular AI-infused products.
- **Likely cause (fill in):** indexing / retrieval / generation

### F09 (factual, new (2025+)) context_recall = 0.00
- **Question:** How does the paper 'Why Do Multi-Agent LLM Systems Fail?' organise the failures it found?
- **Reference:** It introduces the MAST taxonomy of 14 failure modes grouped into three categories: specification and system design issues, inter-agent misalignment, and task verification and termination.
- **Expected paper:** ['Why Do Multi-Agent LLM Systems Fail?']
- **Retrieved (top 3):** [062 - Why Do Multi-Agent LLM Systems Fail.pdf] 'Why Do Multi-Agent LLM Systems Fail?   Mert Cemri1∗ Melissa Z. Pan1∗ Shuyi Yang2∗ Lakshya A Agrawal1 Bhavya Chopra1 Rishabh Tiwari1 Kurt Keutzer1 Aditya Parameswaran1 Dan Klein1   Kannan Ramchandran1 ' || [062 - Why Do Multi-Agent LLM Systems Fail.pdf] '(Tolstoy [1]) “Successful systems all work alike; each failing system has its own problems.” (Berkeley’25)   1 Introduction   Recently, Large Language Model (LLM) based agentic systems have gained sig' || [063 - Towards a Science of Scaling Agent Systems.pdf] 'Why do multi-agent llm systems fail? arXiv preprint arXiv:2503.13657, 2025.   [16] Mingyan Gao, Yanzi Li, Banruo Liu, Yifan Yu, Phillip Wang, Ching-Yu Lin, and Fan Lai. Single- agent or multi-agent sy'
- **Answer:** The paper 'Why Do Multi-Agent LLM Systems Fail?' organizes the failures it found into a comprehensive dataset called MAST-Data, which includes over 1600 annotated traces collected across 7 popular MAS frameworks. To systematically classify these failures, the authors developed the first Multi-Agent System Failure Taxonomy (MAST). This taxonomy was developed through rigorous analysis of 150 traces, guided closely by expert human annotators, and validated by high inter-annotator agreement (κ = 0.88). The failures are categorized into several main categories, including System Design Issues, Inter
- **Likely cause (fill in):** indexing / retrieval / generation

### N08 (numeric, classic (<=2023)) context_recall = 0.00
- **Question:** By how much did ReAct improve the success rate over imitation and reinforcement learning methods on ALFWorld and WebShop?
- **Reference:** By an absolute 34% on ALFWorld and 10% on WebShop, while being prompted with only one or two in-context examples.
- **Expected paper:** ['ReAct: Synergizing Reasoning and Acting in Language Models']
- **Retrieved (top 3):** [037 - ReAct Synergizing Reasoning and Acting in Language Models.pdf] 'Moreover, the advantage of ReAct over Act is consistent across six controlled trials, with relative performance gain ranging from 33% to 90% and averaging 62%. Qualitatively, we saw that, without any ' || [017 - ReAct Synergizing Reasoning and Acting in Language Models.pdf] 'Moreover, the advantage of ReAct over Act is consistent across six controlled trials, with relative performance gain ranging from 33% to 90% and averaging 62%. Qualitatively, we saw that, without any ' || [038 - Reflexion Language Agents with Verbal Reinforcement Learning.pdf] 'Results ReAct + Reflexion significantly outperforms ReAct by completing 130 out of 134 tasks using the simple heuristic to detect hallucinations and inefficient planning. Further, ReAct + Reflexion le'
- **Answer:** The context does not provide specific numerical improvements in success rates for ReAct over imitation and reinforcement learning methods on ALFWorld and WebShop. However, it does mention that ReAct outperforms Act on both ALFWorld and Webshop, and that it achieves an absolute 10% improvement over the previous best success rate on Webshop. For ALFWorld, the best ReAct trial achieves an average success rate of 71%, significantly outperforming the best Act (45%) and BUTLER (37%) trials. For Webshop, ReAct achieves a success rate of 40.0%, which is higher than the success rates of IL (29.1%) and 
- **Likely cause (fill in):** indexing / retrieval / generation


## Lowest factual_correctness

### F04 (factual, 2024) factual_correctness = 0.00
- **Question:** How does Anthropic's 'Building effective agents' distinguish workflows from agents?
- **Reference:** Workflows are systems where LLMs and tools are orchestrated through predefined code paths; agents are systems where LLMs dynamically direct their own processes and tool use, keeping control over how they accomplish the task.
- **Expected paper:** ['Building effective agents']
- **Retrieved (top 3):** [034 - Building effective agents.pdf] '"Agent" can be defined in several ways. Some customers define agents as fully   autonomous systems that operate independently over extended periods, using   various tools to accomplish complex tasks. ' || [033 - A practical guide to building agents.pdf] "Agents are systems that independently accomplish tasks on your behalf.   A workflow is a sequence of steps that must be executed to meet the user’s goal, whether that's resolving a customer service is" || [034 - Building effective agents.pdf] "Engineering at Anthropic   Building effective agents   We've worked with dozens of teams building LLM agents across   industries. Consistently, the most successful implementations   use simple, compos"
- **Answer:** Anthropic's 'Building effective agents' distinguishes workflows from agents by categorizing workflows as systems where LLMs and tools are orchestrated through predefined code paths. In contrast, agents are systems where LLMs dynamically direct their own processes and tool usage, maintaining control over how they accomplish tasks. This distinction highlights that workflows offer predictability and consistency for well-defined tasks, whereas agents are better suited for flexibility and model-driven decision-making at scale.
- **Likely cause (fill in):** indexing / retrieval / generation

### F05 (factual, classic (<=2023)) factual_correctness = 0.00
- **Question:** How many guidelines are proposed in 'Guidelines for Human-AI Interaction', and how are they grouped?
- **Reference:** The paper proposes 18 guidelines, grouped by when they apply during interaction: initially, during interaction, when the system is wrong, and over time.
- **Expected paper:** ['Guidelines for Human-AI Interaction']
- **Retrieved (top 3):** [021 - Guidelines for Human-AI Interaction.pdf] 'Ethics-focused guidelines can be difcult to fully evaluate in a heuristic evaluation, and successful detection of problems may depend on who is performing the evaluation. Our results related to Guide-' || [021 - Guidelines for Human-AI Interaction.pdf] 'In this work, we synthesize over 20 years of learning in   AI design into a small set of generally applicable design guidelines for human-AI interaction. Specifcally, our contri- butions are:   • A co' || [021 - Guidelines for Human-AI Interaction.pdf] 'For over 20 years, the human-computer interaction (HCI) community has proposed principles, guidelines, and strate- gies for designing user interfaces and interaction for appli- cations employing AI in'
- **Answer:** The document proposes 18 generally applicable design guidelines for human-AI interaction. These guidelines are grouped into categories based on their focus and relevance to different aspects of human-AI interaction design. The specific grouping is not detailed in the provided context, but they are validated through multiple rounds of evaluation, including a user study with 49 design practitioners who tested the guidelines against 20 popular AI-infused products.
- **Likely cause (fill in):** indexing / retrieval / generation

### F07 (factual, 2024) factual_correctness = 0.00
- **Question:** Which four modules make up AgentSquare's modular design space for LLM agents?
- **Reference:** Planning, Reasoning, Tool Use and Memory.
- **Expected paper:** ['AgentSquare: Automatic LLM Agent Search in Modular Design Space']
- **Retrieved (top 3):** [049 - AgentSquare Automatic LLM Agent Search in Modular Design Space.pdf] 'It is important to note that our goal is not to propose the most comprehensive, one-size- fits-all LLM agent design space, but rather to demonstrate that our modular design space enables researchers a' || [049 - AgentSquare Automatic LLM Agent Search in Modular Design Space.pdf] 'Memory plays a critical role by storing past thoughts, actions, and observations of agents (Park et al., 2023; Shinn et al., 2024). During the reasoning process, these internal logs are dynamically wr' || [049 - AgentSquare Automatic LLM Agent Search in Modular Design Space.pdf] 'More importantly, ADAS introduces the idea of searching the entire agentic system defined in code space, and propose a Meta Agent Search algorithm that discovers LLM agents outperforming state-of-the-'
- **Answer:** The four modules that make up AgentSquare's modular design space for LLM agents are the planning module (P), the reasoning module (R), the tooluse module (T), and the memory module (M).
- **Likely cause (fill in):** indexing / retrieval / generation


## Lowest reference_coverage

### F06 (factual, classic (<=2023)) reference_coverage = 0.00
- **Question:** To which four classes of system functions does Parasuraman et al.'s model apply levels of automation?
- **Reference:** Information acquisition, information analysis, decision and action selection, and action implementation; each can be automated at a different level on a scale from low (fully manual) to high (fully automatic).
- **Expected paper:** ['A model for types and levels of human interaction with automation']
- **Retrieved (top 3):** [023 - A model for types and levels of human interaction with automation.pdf] 'Our goal is not to de- bate the theoretical structure of the human cognitive system but to propose a structure that is useful in practice. In this respect, the conceptualization shown in Fig. 1 provid' || [023 - A model for types and levels of human interaction with automation.pdf] 'The present paper is concerned with human performance in automated sys- tems. We therefore use a definition that emphasizes human-ma- chine comparison and define automation as a device or system that ' || [023 - A model for types and levels of human interaction with automation.pdf] 'Authorized licensed use limited to: Oulu University. Downloaded on October 15,2026 at 14:02:14 UTC from IEEE Xplore. Restrictions apply.290 IEEE TRANSACTIONS ON SYSTEMS, MAN, AND CYBERNETICS—PART A: S'
- **Answer:** Parasuraman et al.'s model applies levels of automation to four classes of system functions: information acquisition, information analysis, decision and action selection, and action implementation.
- **Likely cause (fill in):** indexing / retrieval / generation

### F09 (factual, new (2025+)) reference_coverage = 0.00
- **Question:** How does the paper 'Why Do Multi-Agent LLM Systems Fail?' organise the failures it found?
- **Reference:** It introduces the MAST taxonomy of 14 failure modes grouped into three categories: specification and system design issues, inter-agent misalignment, and task verification and termination.
- **Expected paper:** ['Why Do Multi-Agent LLM Systems Fail?']
- **Retrieved (top 3):** [062 - Why Do Multi-Agent LLM Systems Fail.pdf] 'Why Do Multi-Agent LLM Systems Fail?   Mert Cemri1∗ Melissa Z. Pan1∗ Shuyi Yang2∗ Lakshya A Agrawal1 Bhavya Chopra1 Rishabh Tiwari1 Kurt Keutzer1 Aditya Parameswaran1 Dan Klein1   Kannan Ramchandran1 ' || [062 - Why Do Multi-Agent LLM Systems Fail.pdf] '(Tolstoy [1]) “Successful systems all work alike; each failing system has its own problems.” (Berkeley’25)   1 Introduction   Recently, Large Language Model (LLM) based agentic systems have gained sig' || [063 - Towards a Science of Scaling Agent Systems.pdf] 'Why do multi-agent llm systems fail? arXiv preprint arXiv:2503.13657, 2025.   [16] Mingyan Gao, Yanzi Li, Banruo Liu, Yifan Yu, Phillip Wang, Ching-Yu Lin, and Fan Lai. Single- agent or multi-agent sy'
- **Answer:** The paper 'Why Do Multi-Agent LLM Systems Fail?' organizes the failures it found into a comprehensive dataset called MAST-Data, which includes over 1600 annotated traces collected across 7 popular MAS frameworks. To systematically classify these failures, the authors developed the first Multi-Agent System Failure Taxonomy (MAST). This taxonomy was developed through rigorous analysis of 150 traces, guided closely by expert human annotators, and validated by high inter-annotator agreement (κ = 0.88). The failures are categorized into several main categories, including System Design Issues, Inter
- **Likely cause (fill in):** indexing / retrieval / generation

### DD01 (deep_detail, classic (<=2023)) reference_coverage = 0.00
- **Question:** In the Generative Agents architecture, which three factors are combined to decide which memories are retrieved?
- **Reference:** Recency (exponential decay since last access), importance (a score the model assigns to the memory) and relevance (embedding similarity to the current situation); these are normalised and combined into a retrieval score.
- **Expected paper:** ['Generative Agents: Interactive Simulacra of Human Behavior']
- **Retrieved (top 3):** [068 - Generative Agents Interactive Simulacra of Human Behavior.pdf] 'Generative agents take their current environment and past experiences as input and gener- ate behavior as output. Underlying this behavior is a novel agent ar- chitecture that combines a large languag' || [068 - Generative Agents Interactive Simulacra of Human Behavior.pdf] 'In this scenario, the end user only set Isabella’s initial intent to throw a party and Maria’s crush on Klaus: the social behaviors of spreading the word, decorating, asking each other out, arriving a' || [068 - Generative Agents Interactive Simulacra of Human Behavior.pdf] 'For instance, Isabella Rodriguez, who works at a coffee shop, might accrue the following observations over time: (1) Isabella Rodriguez is setting out the pastries, (2) Maria Lopez is studying for a C'
- **Answer:** The three factors combined to decide which memories are retrieved in the Generative Agents architecture are relevance, recency, and importance.
- **Likely cause (fill in):** indexing / retrieval / generation
