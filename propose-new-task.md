Propose a task
## 01 Task Name
### Example: 
    
    k2-horizon-model-integration

>Provide a short, descriptive name for your task.

## 02 Agent Instructions

### Example

    ## Background
    ...

    ## Task
    ...

    ## Constraints
    ...

    ## Success Criteria
    ...

> Paste the full instruction.md file for this task

## 03 Difficulty & Specification

### Example

    The solver must investigate how decode-step batching, scheduling, batch size, and cache placement interact on the supplied H100...


> Provide evidence/reasoning for why this task is meaningfully difficult for frontier models, with Grok 4.7 in mind; justify any design choices.

## 04 Environment

### Example

    The starting code is a pinned, K2-enabled llama.cpp source archive with...

> Provide specification on the environment for the proposed task (starting code, datasets, tools, hardware, time budget, memory/storage requirements, dependencies, agent feedback tool, etc.)

## 05 Verifiers

### Example

    Protected test.sh builds the submitted code after applying the patch to...

> Explain your proposed verifier checks, and why they properly assess correctness and performance for this task.

## 06 Reward

### Example

For a valid submission, R = max(0, 1 - 1/S), where S is calibrated by...


> Describe the reward structure for this task, and justify why. Provide methodology for calibrating target metrics to be used in reward calculation.

## 07 Baseline

### Example

The baseline packages the unchanged K2-enabled starting code...

> Describe the trivial solution the agent is given to improve upon; this is what baseline.sh contains

## 08 Citations

> Cite any papers, engineering blogs, documentation, etc. relevant to your task proposal

## 09 Time budget
### Example: 

    15 hours

> Number of hours needed to complete the task, up to 15 hours. Invoices will only be paid up to this budget, including this proposal and revision time.