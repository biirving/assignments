# AI assistance log: Assignment 5

**Tool:** Claude Code (model: Claude Fable 5.2), used in VS Code
**Dates:** 2026-11-30 to 2026-12-10

**Scope:** This log covers two parts of the session only: the assistant's work on the report
(`writeup.tex`) and how it structured the error analysis (`error_analysis.py`, report
section 4.2). The rest of the session is not included here: the data download and
preprocessing, the GMM and network code, the training runs and other experiment scripts, and
the tutoring on EM and backpropagation.

Student prompts are quoted word for word, typos included. Assistant replies are condensed
summaries, not full transcripts. Prompts about producing this log itself are left out.

---

## Part A: The report

### 1. Part 1, first draft (2026-11-30)

**Prompt:** "Hey fable- I want to do this assignment, assignment 5, on this dataset  Transcriptomic diversity of cell types across the adult human brain"

**Response (summary):** The assistant read the assignment handout, looked up the dataset on CZ CELLxGENE, and wrote a first draft of Part 1 in `writeup.tex`: the research question, the dataset description (source, what one observation is, features, target, size, class imbalance, concerns) and the experimental plan (split by 10x sample, preprocessing, metrics, comparisons). The student then edited this draft, adding among other things the plain-language description of an observation, the point about unmeasured RNA molecules, and the linear probe.

### 2. Plain-language description of an observation (2026-12-01)

**Prompt:** "One cell nucleus from postmortem adult human brain tissue, sequenced with single-nucleus RNA-seq (10x Chromium 3' v3). Each nucleus comes from one dissection (a small anatomical region) of one donor. In laymans terms: gimme blurb on what this means in laymans"

**Response (summary):** The assistant explained the sentence in plain terms: each row is one nucleus, each column a gene, and each entry how many RNA molecules of that gene were captured. The student wrote their own version of this into section 1.2.

### 3. Part 2, filling in the open items (2026-12-07)

**Prompt:** "Can we finish up part 2 writeup first?"

**Response (summary):** The Part 2 text already existed in the file with three items marked TODO. The assistant computed the missing numbers from the saved sweep results and a cross-tabulation of superclusters against GMM components, then:
- added the sweep table (log-likelihood, BIC, adjusted Rand index, share of unsure nuclei, iterations, mean and standard deviation over three seeds);
- replaced values that had been read off the figure with exact ones, and corrected one (the gain from K = 5 to K = 31 is about 21 nats, not 26);
- wrote the paragraphs on which superclusters are recovered, split or merged, with an example table, and the paragraphs on Splatter and on how unsure the GMM is.

It flagged that it had written "I expected Splatter to be scattered over many components" on the student's behalf and asked them to check it.

### 4. Part 3, from the student's handwritten notes (2026-12-08)

**Prompts:** "I have some notes I want to give you for the part 3 writeup before we do that one", then "Finish my part 3 writeup from the backpro notes? from the pdf?\"

**Response (summary):** The assistant read the student's handwritten backpropagation notes (softmax derivative by the quotient rule in two cases, the cancellation to ŷ − y, the hidden-layer delta, gradient descent over a batch) and wrote Part 3 following them:
- 3.1: architecture, weight shapes, role of ReLU and softmax, loss;
- 3.2: the derivation in the order of the notes, then the matrix form that matches the student's `backward`;
- 3.3: optimizer, learning rate, batch size, initialization, early stopping, and the training figure, using numbers from the training logs;
- 3.4: the three sanity checks and their results.

It chose one notation (z before the activation, a after) where the notes mixed two, and said so.

### 5. Checking Part 3 against the handout (2026-12-08)

**Prompt:** "So is part  3 done?"

**Response (summary):** Yes. The assistant listed each Part 3 requirement against the code and the text, and flagged two loose ends: Part 1.3 described the network as one hidden layer while the base network has three, and the code still had an open comment about bias terms.

### 6. Cutting for length and writing Part 4 (2026-12-08)

**Prompt:** "Lets cut down then. And then, lets move forward with part 4 writing"

**Response (summary):** The report was at the 10-page limit with Parts 1 to 3 only. The assistant:
- changed the font from 11pt to 10pt and tightened spacing;
- moved the GMM sweep figure and the component example table to an appendix;
- turned the class-imbalance table and two bullet lists into short paragraphs, and removed one paragraph in 2.3 that repeated another;
- changed Part 1.3 to match the variants that were run;
- wrote Part 4: 4.1 (results table for the baselines, the base network and the variants, with a paragraph on each comparison), 4.2 (error and subgroup analysis, see Part B), 4.3 (directly supported, plausible, unresolved).

It listed every cut, and left a marked TODO for the test-set numbers, which had not been run.

### 7. Test-set numbers (2026-12-08)

**Prompt:** "Run it and fill it in. I will finish reflection, and submit tomorrow"

**Response (summary):** The assistant ran the test-set evaluation once and replaced the TODO in 4.1 with one paragraph of results.

### 8. Where Part 4 is (2026-12-09)

**Prompt:** "Are you sure the part 4 writeup is in writeup.tex"

**Response (summary):** Yes, with the line number. The student had the Assignment 4 file of the same name open.

### 9. Probe and held-out donor paragraphs (2026-12-10)

**Prompts:** "Run the linear probe", and while it ran, "Is there another held out dataset? Or could we train a network on 3 of the donors, hold one out, and see what happens on the 4th donor?"

**Response (summary):** After running both experiments, the assistant added one paragraph for each to 4.2, with their tables in the appendix, and updated 4.3: the probe moved from "unresolved, not run" to a plausible explanation of why the network matches the labels better than the GMM.

### 10. Comparing the GMM with the network (2026-12-10)

**Prompt:** "How do I even compare the GMM results to the neural network results? i DON'T SEE auroc and accuracy reported for the gmm?"

**Response (summary):** The assistant explained that the GMM has no accuracy because its components have no names, and that the AUROC values in 4.2 measure how well each signal predicts network errors, not classification. It proposed naming each component after its majority supercluster and scoring that as a classifier, and ran it. The result went into Part 5.

### 11. Part 5 (2026-12-10)

**Prompt:** "Finish the reflection please."

**Response (summary):** The student had written the heading and the first two sentences of the conclusions. The assistant kept those and wrote the rest: three paragraphs of findings, three limitations, one next experiment (its own suggestion: fit the GMM on the network's last hidden layer) and the reproducibility paragraph.

### 12. Compression to 10 pages (2026-12-10)

**Prompt:** "Needs to fit on 10 pages. Do some compression"

**Response (summary):** The main text was one page over. The assistant moved the sweep table to the appendix, tightened spacing, shrank two figures, and shortened paragraphs in Parts 2 to 5 without removing any result. It reported each change, including one caution it had cut.

---

## Part B: The error analysis

### 13. Design of the error analysis (2026-12-06 to 2026-12-07)

**Prompts:** "Then lets move to part 4", and after the assistant proposed K = 31 for the GMM, "That's fine lets keep going"

**Response (summary):** The assistant wrote `error_analysis.py` and chose its structure. The script takes the base network and the K = 31 GMM on the validation split and asks where the network is wrong, in five ways:
- **By GMM component:** each nucleus is assigned to its highest-responsibility component. For every component the script reports its size, its main supercluster, its purity (the share of its nuclei in that supercluster) and the network's error rate, and the Spearman correlation between purity and error rate.
- **By GMM confidence:** the network's error rate and share of all errors in four bins of the maximum responsibility.
- **Does the GMM add information:** a logistic regression predicts whether the network is wrong, fit on half of the validation set and scored by AUROC on the other half, from the network's own uncertainty, the entropy of the GMM responsibilities, the component, and combinations.
- **By subgroup:** accuracy and macro-F1 per donor and per brain region.
- **Top confusions:** the ten most common (true, predicted) pairs.

It also made the figure: purity against error rate per component, and error rate by maximum responsibility.

The first three were the assistant's way of turning the student's question (are the network's errors in nuclei the GMM is unsure about?) into measurements. The comparison with the network's own confidence follows the plan in Part 1.3.

### 14. Writing it up (2026-12-08)

**Prompt:** "Lets cut down then. And then, lets move forward with part 4 writing" (same prompt as entry 6)

**Response (summary):** The assistant wrote section 4.2 from the script's output, one paragraph per analysis above, and stated the main reading: the errors follow which component a nucleus is in (three mixed components hold 71% of them), not how unsure the GMM is (87% are on nuclei the GMM assigns confidently). It noted the limits: one seed, no spinal cord nuclei in validation, and that per-group macro-F1 is distorted by rare classes.
