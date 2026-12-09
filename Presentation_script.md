# Two-dimensional parallelism for GPT-2 training

Team 1 | 12-minute slot. Slides 1–14 run to 10:00, which leaves about two minutes for questions. Slides 15 and 16 are backups for Q&A.

Speaker A presents slides 1–8 and Speaker B presents slides 9–14. In Q&A, A takes FP16 questions (slide 16) and B takes bucketing questions (slide 15).

## 1. Two-dimensional parallelism for GPT-2 training

Speaker A · 0:00–0:20

Hello everyone. We’re Team 1, Hagyeong Lee and Seungmin Lee. We trained GPT-2 on four GPUs and asked one question. If we change how those GPUs share the work, how much faster can training get?

## 2. Tasks 1–3: Which layout trains GPT-2 fastest?

Speaker A · 0:20–0:50

We had four K80 GPUs. On one node, all four stages of a pipeline could talk locally. On two nodes, two GPUs sat on each node, so some traffic had to cross the network. We wanted to know which traffic to send across, what each layout cost in memory, and whether the answer changed with batch size or model size.

## 3. Tasks 1–3: Data, tensor and pipeline parallelism

Speaker A · 0:50–1:40

Follow the four colors down the slide. Each color is the same layer in all three diagrams. At the top, both GPUs hold all four layers. That’s data parallelism: each GPU trains a full copy on different examples, and the copies average their gradients.

In the middle, both GPUs see the same examples, but each owns half of every layer, so they exchange partial results inside the model. At the bottom, GPU 0 owns the first two layers and GPU 1 owns the last two. Once GPU 0 hands a microbatch to GPU 1, it can start the next one.

## 4. Tasks 1–3: Experimental plan

Speaker A · 1:40–2:05

We tuned the single-node pipeline first, then compared the two hybrids on two nodes, and repeated that comparison with GPT-2 small. The main runs used a global batch of sixteen, and we timed the last 190 of 200 steps.

## 5. Task 1: PP4 peaked at eight microbatches

Speaker A · 2:05–2:55

We kept the stage split from Assignment 2 and changed only the number of microbatches. The dashed line shows what four equally fast stages could achieve. The measured curve peaks at eight microbatches: 1,793 tokens per second, or 2.29 times the run with one microbatch.

At sixteen, each microbatch held a single example and throughput fell by 4.1 percent. Compute time rose from 2,187 to 2,286 milliseconds, so the extra overlap didn’t pay for itself. The table shows peak memory. GPU 3 is always the highest because it holds the vocabulary projection. Its peak fell from 7.00 GiB with one microbatch to 6.33 with eight.

## 6. Task 1: Where pipeline stages wait

Speaker A · 2:55–3:30

Here’s why more microbatches help. In the first forward pass, GPU 1 waits for GPU 0, and GPU 2 waits for GPU 1. With eight microbatches, each stage works in eight of the eleven slots, so ideal utilization is 72.7 percent. We also moved one block off the last stage. Peak memory fell from 6.33 to 5.69 GiB, while throughput barely changed.

## 7. Task 2: Which communication crosses nodes?

Speaker A · 3:30–4:25

Now put two GPUs on each node. In the figure, solid lines carry TP results and dashed lines carry DP gradients. On the left is inner placement. The tensor-parallel pair shares a node, so TP results stay local and gradient averaging crosses the network. Outer placement, on the right, flips that. Matching weights share a node, so gradients stay local and TP results cross nodes.

We checked both layouts against a single GPU over twenty steps with dropout disabled. At batch six, both passed. At batch four, both exceeded tolerance at the same two steps, so placement didn’t cause that gap.

## 8. Task 2: Outer placement was fastest at batch 16

Speaker A · 4:25–5:15

At batch sixteen, outer placement was fastest at 1,733 tokens per second. It used the same 7.38 GiB as inner, less than DP4 or TP4. Both placements move almost the same data each step: about 777 MiB of gradients and 768 MiB of TP results. What matters is which one crosses nodes.

Read the dark bars. Keeping gradient averaging inside each node cut DP time from 638 to 81 milliseconds. TP got slower, but by less. On rank zero, total collective time fell by about 188 milliseconds. Does that lead hold at larger batches? My teammate will take it from here.

## 9. Task 2: Testing the crossover prediction

Speaker B · 5:15–6:05

Thanks. TP traffic grows with the batch. DP traffic doesn’t, because the number of parameters stays the same. So a large enough batch should favor inner placement. We fitted lines through batches eight and sixteen. They cross at about 24.2, so above roughly 24 the fit predicts inner would be faster.

Then we tested batch 24. Outer still spent less time in collectives, 781 milliseconds against 883 for inner, because its TP time grew more slowly than the fit predicted. Batches 26 and 28 ran out of GPU memory, so we couldn’t observe a reversal.

## 10. Task 3: Why we tested weight sharing

Speaker B · 6:05–7:10

For the other hybrid, each node runs a two-stage pipeline, and matching stages average gradients across nodes. Before trusting its speed, we checked its loss against the provided model.

Our default pipeline updated the input embedding and the output weights separately, while the Hugging Face reference shares one set. At batch six, the loss difference went above ten to the minus three, at steps twelve and sixteen. We tested the cause from both sides. Giving the reference separate weights made the check pass. Then we tied the weights in our pipeline: add the two gradients, average the sum across replicas once, and update both copies. That passed too. The performance sweep on the next slide uses the default untied pipeline.

## 11. Task 3: DP × PP peaked at four microbatches

Speaker B · 7:10–7:40

With two stages, four microbatches gave the best throughput, 1,417 tokens per second. That looks different from the eight we chose on one node, but count the examples. PP4 gets all sixteen. Each two-stage replica gets eight. Both peaks come at two examples per microbatch. Eight microbatches would improve the ideal schedule, but measured compute grew from about 2.04 to 2.12 seconds.

## 12. Tasks 2–3: Choosing a layout for GPT-2 medium

Speaker B · 7:40–8:30

So which layout for GPT-2 medium? On one node, PP4 was fastest at 1,793 tokens per second. Across two nodes, outer DP with TP led at 1,733. That’s 22 percent faster than DP with PP, for 0.86 GiB more memory.

The last column shows why. DP4 sends 1,354 MiB of gradients across nodes every step, which takes 831 milliseconds. Outer keeps its 777 MiB of gradients local, at 81 milliseconds, and pays 524 for TP. DP with PP spends less time on gradients than DP4, but its pipeline compute takes about two seconds per step.

## 13. Extra question: Tasks 2–3 with GPT-2 small

Speaker B · 8:30–9:25

We repeated the comparison with GPT-2 small. Did the ranking change? Yes. On two nodes, plain DP4 was fastest at 4,428 tokens per second, and DP with PP overtook outer DP with TP among the hybrids.

Here’s how it scales. Compute grows with tokens times the hidden size squared. TP traffic grows with tokens times the hidden size. DP traffic depends only on the number of parameters. GPT-2 small is narrower, so TP moves more bytes for each unit of compute. Meanwhile, DP4’s gradient payload shrank from 1,354 to 475 MiB per step. Both effects push away from tensor parallelism.

## 14. Tasks 1–3: Our choices for this cluster

Speaker B · 9:25–10:00

On this cluster, we’d use PP4 with eight microbatches on one node. Across two nodes, we’d choose outer DP with TP for GPT-2 medium and DP4 for GPT-2 small. The other choice could win with a larger vocabulary projection relative to the blocks, with larger batches or longer sequences, where TP traffic grows and DP traffic doesn’t, or with GPUs that have more memory. Thank you. We’re happy to take questions.

## 15. Q&A for Tasks 2–3: Gradient bucketing

Speaker B · Q&A only

Without bucketing, we averaged each parameter gradient separately. We then combined gradients on the same device and of the same data type before calling all-reduce. In DP with PP, the largest setting brought us from 293 calls down to two. Each process controls two GPUs, so there’s still one call per GPU.

The amount of data stayed the same at about 1,550 MiB per process per step. Throughput went from 1,424 to 1,427 tokens per second. In these fifty-step measurements, fewer calls made very little difference to end-to-end throughput.

## 16. Backup: FP16 gradient communication

Speaker A · Q&A only

Our main results are FP32. We also tried sending DP gradients in FP16 while keeping compute in FP32. That halves every DP payload. DP4 gained the most, 16.5 percent, reaching 1,957 tokens per second, which is faster than outer DP with TP. Outer barely changed because its gradients already stay inside each node. So with FP16 gradient communication, the two-node ranking for GPT-2 medium would favor DP4. We measured throughput only; we didn’t check FP16 loss over a long run.
