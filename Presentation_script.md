# Two-dimensional parallelism for GPT-2 training

Team 1 | 12-minute presentation. Slides 1–14 run to 11:30. Slide 15 is for questions.

## 1. Two-dimensional parallelism for GPT-2 training

0:00–0:15

Hello everyone. We’re Team 1, Hagyeong Lee and Seungmin Lee. We trained GPT-2 on four GPUs and asked a practical question. If we change how those GPUs share the work, how much faster can training get?

## 2. Tasks 1–3: Which layout trains GPT-2 fastest?

0:15–0:45

We had four K80 GPUs throughout the experiment. On one node, we could connect all four stages of a pipeline locally. On two nodes, we had two GPUs on each node, so some part of training had to cross the network. We wanted to know which part to send across, how much memory each layout needed, and whether the answer would change with batch size or model size.

## 3. Tasks 1–3: Data, tensor and pipeline parallelism

0:45–1:30

Follow the four colors down the slide. Each color stands for the same layer in all three diagrams. At the top, both GPUs have all four colors. That’s data parallelism: each GPU trains a full copy on different examples, and the replicas average their gradients.

In the middle, both GPUs see the same examples, but each owns only half of each layer. They exchange partial results inside the model. At the bottom, GPU 0 owns the first two layers and GPU 1 owns the last two. Once GPU 0 passes a microbatch to GPU 1, it can start the next one. Those are the two ways we’ll split each data-parallel replica.

## 4. Tasks 1–3: Experimental plan

1:30–1:45

We started with the single-node pipeline, compared the two hybrid approaches on two nodes, and repeated the comparison with GPT-2 small. For the main comparisons, we used a global batch of sixteen and timed the final 190 of 200 steps.

## 5. Task 1: PP4 peaked at eight microbatches

1:45–2:40

We kept the stage split from Assignment 2 and changed only the number of microbatches. The dashed line shows what four equally fast stages could achieve. Smaller microbatches let more stages work at the same time, so that line keeps rising.

The measured curve peaks at eight. We got about 1,793 tokens per second, or 2.29 times the throughput with one microbatch. Going to sixteen left just one example in each microbatch, and throughput fell by four percent. Smaller matrix operations and extra launches or transfers could explain part of that drop. Our timing doesn’t separate those effects.

## 6. Task 1: Where pipeline stages wait

2:40–3:20

Look at the first forward microbatch. GPU 1 has to wait for GPU 0, and GPU 2 has to wait for GPU 1. With eight microbatches, each stage works in eight of the eleven ideal slots per pass.

We also moved one block off the final stage, which holds the vocabulary projection. Peak memory fell from 6.33 to 5.69 GiB. Throughput rose by just ten tokens per second, less than the difference between two baseline runs. The clearer benefit of that change was memory.

## 7. Task 2: Which communication crosses nodes?

3:20–4:25

Now put two GPUs on each node. On the left, GPUs 0 and 1 compute different halves of the same layers. They exchange tensor-parallel results locally. When they average gradients with the other replica, the dashed lines cross the node boundary. On the right, the placement flips. Matching weights sit on the same node, so gradients stay local and tensor-parallel results cross between nodes.

We checked both layouts against a single GPU over twenty steps with dropout disabled. At batch six, both passed. At batch four, we ran the outer layout as an additional check. It matched inner at every step, including steps eighteen and nineteen, where both exceeded tolerance. Changing placement didn’t explain that discrepancy. What did change with placement was performance.

## 8. Task 2: Outer placement was fastest at batch 16

4:25–5:25

At batch sixteen, outer placement was fastest of these four configurations, at 1,733 tokens per second. The bars on the right explain the ranking. Read the dark segments first: bringing gradient averaging inside each node cut DP time from about 638 to 81 milliseconds. Moving TP in the other direction cost time, but by a smaller amount.

On rank zero, total collective time fell by about 188 milliseconds. The whole step became only 117 milliseconds shorter because the rest of the step took longer. That distinction matters when we use communication time to predict what happens at a different batch size.

## 9. Task 2: Testing the crossover prediction

5:25–6:40

Our prediction came from two measurements per layout, at batch sizes eight and sixteen. Doubling the batch doubled the TP activation payload. The DP gradient payload stayed fixed because the model had the same parameters. That made outer placement increasingly expensive relative to inner.

We fitted the two lines shown here. They intersect at about 24.2, so we ran both layouts at batch twenty-four. Look at the outer measurement in the lower right. Outer took about 781 milliseconds in collectives, compared with 883 for inner. Its TP time grew more slowly than the fit predicted. Outer also kept a small throughput lead.

We tried batches twenty-six and twenty-eight, but both layouts ran out of GPU memory during loss calculation. So we can show where the lines predicted a crossover and how close the throughput results got. We didn’t observe a reversal.

## 10. Task 3: Why we tested weight sharing

6:40–7:55

For the other hybrid, each node runs a two-stage pipeline. The two nodes average gradients between matching stages. Before using the performance results, we checked whether this pipeline trained like the provided single-GPU model.

At batch six, the default pipeline exceeded the loss tolerance twice. We had a specific reason to test weight sharing: the pipeline updated its input embedding and output weights independently, while the Hugging Face reference shared those weights.

We tested that difference from both directions. First, we kept the pipeline and gave the reference independent weights. The maximum loss difference fell below tolerance. Then we kept the original reference and changed our pipeline code. We added the two gradients, averaged the sum across replicas once, and used the same gradient for both copies. That check also passed, with a maximum difference of about seven millionths. The performance sweep on the next slide used the default untied pipeline.

## 11. Task 3: DP × PP peaked at four microbatches

7:55–8:50

With two stages per pipeline, four microbatches gave the highest throughput, about 1,417 tokens per second. At first that looks different from the eight we chose on one node. But look at how many examples each pipeline receives. PP4 gets all sixteen. Each two-stage replica gets eight. Both peaks correspond to two examples per microbatch.

At four microbatches, this shorter pipeline is already eighty percent utilized in the ideal schedule. Going to eight improves that ideal figure, but the measured compute interval actually grew from about 2.04 to 2.12 seconds. Filling more slots didn’t make the step faster.

## 12. Tasks 2–3: Choosing a layout for GPT-2 medium

8:50–9:55

Which would we choose for GPT-2 medium? First check the node column. PP4 ran on one node and reached 1,793 tokens per second with the original stage split. Among the two-node layouts, outer DP with TP led at 1,733.

The comparison with DP and PP comes with a trade-off. Outer DP with TP was twenty-two percent faster than the best run in the default untied pipeline sweep with the fourteen-twelve split. It also needed 0.86 GiB more peak GPU memory. The two-stage pipeline spent less time on DP communication than DP4, but its longer compute interval outweighed that saving. For this model and batch size, we would choose outer placement when the GPUs are split across two nodes.

## 13. Extra credit: Tasks 2–3 with GPT-2 small

9:55–11:00

We repeated the comparison at the same batch size with GPT-2 small. Read down the right-hand column. On two nodes, plain DP4 led at 4,428 tokens per second. Among the two hybrids, DP with PP also moved ahead of outer DP with TP. These two-node numbers for the small model are medians of three runs.

Why might the ranking change? DP4 had much less to synchronize: its gradient payload fell from about 1,354 to 475 MiB per step. Narrower transformer blocks also do less projection work per byte of TP activation traffic, while each TP rank still computes the vocabulary projection. These effects fit the observed ranking, although we didn’t measure each contribution separately.

## 14. Tasks 1–3: Our choices for this cluster

11:00–11:30

On this cluster, we’d use PP4 with eight microbatches when all four GPUs are on one node. Across two nodes, we’d choose outer DP with TP for GPT-2 medium and DP4 for GPT-2 small. The hardware stayed the same, but changing the model changed which communication cost was worth paying. Thank you. We’re happy to take questions.

## 15. Q&A for Tasks 2–3: Gradient bucketing

Q&A only

Without bucketing, we averaged each parameter gradient separately. We then combined gradients on the same device and of the same data type before calling all-reduce. In DP with PP, the largest setting brought us from 293 calls down to two. Each process controls two GPUs, so there’s still one call per GPU.

The amount of data stayed the same at about 1,550 MiB per process per step. Throughput went from 1,424 to 1,427 tokens per second. In these fifty-step measurements, fewer calls made very little difference to end-to-end throughput.
