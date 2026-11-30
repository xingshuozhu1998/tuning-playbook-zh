# Deep Learning Tuning Playbook

*Google 未对本项目提供官方产品支持。*

**Varun Godbole<sup>&dagger;</sup>, George E. Dahl<sup>&dagger;</sup>, Justin Gilmer<sup>&dagger;</sup>, Christopher J. Shallue<sup>&Dagger;</sup>, Zachary Nado<sup>&dagger;</sup>**


&dagger; Google Research, Brain Team

&Dagger; 哈佛大学

## Table of Contents

-   [本文档面向哪些读者？](#who-is-this-document-for)
-   [为什么需要一份调优指南？](#why-a-tuning-playbook)
-   [新项目启动指南](#guide-for-starting-a-new-project)
    -   [选择 model architecture](#choosing-the-model-architecture)
    -   [选择 optimizer](#choosing-the-optimizer)
    -   [选择 batch size](#choosing-the-batch-size)
    -   [选择初始配置](#choosing-the-initial-configuration)
-   [用科学方法提升模型性能](#a-scientific-approach-to-improving-model-performance)
    -   [渐进式调优策略](#the-incremental-tuning-strategy)
    -   [Exploration 与 exploitation](#exploration-vs-exploitation)
    -   [选择下一轮实验的目标](#choosing-the-goal-for-the-next-round-of-experiments)
    -   [设计下一轮实验](#Designing-the-next-round-of-experiments)
    -   [判断是否采用 training pipeline 改动或 hyperparameter 配置](#Determining-whether-to-adopt-a-training-pipeline-change-or-hyperparameter-configuration)
    -   [Exploration 结束后](#After-exploration-concludes)
-   [确定每次 training run 的步数](#Determining-the-number-of-steps-for-each-training-run)
    -   [训练未处于 compute-bound 状态时，如何决定训练时长](#Deciding-how-long-to-train-when-training-is-not-compute-bound)
    -   [训练处于 compute-bound（受算力限制）状态时，如何决定训练时长](#Deciding-how-long-to-train-when-training-is-compute-bound)
-   [关于 training pipeline 的补充建议](#Additional-guidance-for-the-training-pipeline)
    -   [优化 input pipeline](#Optimizing-the-input-pipeline)
    -   [评估模型性能](#evaluating-model-performance)
    -   [保存 checkpoint 并在训练结束后选出最佳 checkpoint](#Saving-checkpoints-and-retrospectively-selecting-the-best-checkpoint)
    -   [设置实验跟踪](#Setting-up-experiment-tracking)
    -   [Batch normalization 的实现细节](#Batch-normalization-implementation-details)
    -   [多主机 pipeline 的注意事项](#Considerations-for-multi-host-pipelines)
-   [常见问题](#faqs)
-   [致谢](#acknowledgments)
-   [引用](#citing)
-   [参与贡献](#contributing)

## Who is this document for?

本文档面向希望**尽可能提升 deep learning（深度学习）模型性能**的工程师和研究人员，包括个人和团队。我们假设读者了解 machine learning（机器学习）和 deep learning 的基本概念。

本文重点讨论 **hyperparameter tuning（超参数调优）的过程**。我们也会谈到 deep learning 训练的其他方面，例如 pipeline（流水线）的实现和优化，但只介绍其中一部分。

我们假设要解决的是 supervised learning（监督学习）问题，或与其非常相似的问题，例如 self-supervised learning（自监督学习）。本文中的部分建议也可能适用于其他类型的问题。

## Why a tuning playbook?

目前，要让 deep neural network（深度神经网络）在实际应用中表现良好，需要付出惊人数量的繁琐劳动，还要做大量猜测。更棘手的是，人们用来取得良好 deep learning 结果的实际做法很少有文档记录。论文为了让叙述更简洁，往往对取得最终结果的过程一笔带过。解决商业问题的 machine learning 工程师也很少有时间回顾和归纳工作方法。即便教材作者有足够的应用经验给出有用建议，教材通常也偏重基本原理，少有操作指导。在筹备本文档时，我们找不到一份全面说明*如何用 deep learning 取得良好结果*的资料。能找到的只有博客和社交媒体上的零散建议、藏在论文附录里的技巧、偶尔出现的单个项目或 pipeline 案例，以及许多未解的疑惑。经验丰富的 deep learning 从业者与经验较少的从业者即便使用表面相似的方法，结果也可能相差很远。与此同时，这些专家也坦言，自己的一些做法可能缺乏充分依据。随着 deep learning 日趋成熟、影响不断扩大，从业者需要更多介绍可行做法的资料，尤其是取得良好结果时至关重要的实践细节。

我们是由五名研究人员和工程师组成的团队，多年来一直从事 deep learning，有些成员早在 2006 年就已开始。我们用 deep learning 解决过从语音识别到天文学的各类问题，并从中学到了很多。本文档源于我们训练神经网络、培训新的 machine learning 工程师，以及为同事提供 deep learning 实践建议的经验。我们很高兴看到 deep learning 从少数学术实验室研究的 machine learning 方法，发展为支撑数十亿人使用的产品的技术。作为一门工程学科，deep learning 仍处于起步阶段，我们希望本文档能鼓励更多人参与整理和完善该领域的实验流程。

本文档是在梳理我们自己的 deep learning 工作方法时形成的，反映的是作者写作时的观点，不应视为客观事实。我们亲身遇到的困难使 hyperparameter tuning 成为本文的重点，本文也讨论了我们工作中遇到的其他重要问题，以及我们见过的失败情况。我们希望随着认识变化，持续补充和更新这份文档。例如，排查和缓解训练失败的内容依据近期结果与正在进行的研究，所以两年前我们还写不出这部分。随着新结果出现、工作流程改进，我们的一些建议也难免需要更新。我们还不知道*最优的* deep learning 做法。要找到它，从业者需要先开始记录和讨论各种方法。因此，如果读者发现我们的建议存在问题，我们希望读者能提供替代建议和有说服力的证据，以便更新本指南。我们也期待看到提出不同建议的其他指南，便于从业者共同探索最佳实践。所有标有 🤖 的章节都是我们希望进一步研究的方向。直到尝试写这份指南，我们才充分意识到，deep learning 从业者的日常工作中还有许多有趣且长期被忽视的研究问题。

## Guide for starting a new project

调优涉及的许多决定都可以在项目开始时定下来，之后只需在情况发生变化时偶尔重新考虑。

以下建议建立在这些假设之上。

-   问题定义、数据清洗等基本工作已完成到足以投入时间选择 model architecture（模型架构）和训练配置的程度。
-   已有一套可执行训练和评估的 pipeline，能方便地对感兴趣的各种模型运行训练和预测任务。
-   已选择并实现合适的指标。这些指标应尽可能反映部署环境中会测量的指标。

### Choosing the model architecture

***概要：*** *启动新项目时，尽量复用已经可用的模型。*

-   先用一种成熟且常用的 model architecture 把模型跑通，之后仍可构建定制模型。
-   Model architecture 通常含有多个 hyperparameter（超参数），决定模型大小和其他细节，例如层数、层宽和 activation function（激活函数）的类型。
    -   因此，选择 model architecture 实际上是在选择一族模型。每组模型 hyperparameter 取值对应其中一个模型。
    -   我们会在[选择初始配置](#choosing-the-initial-configuration)和[用科学方法提升模型性能](#a-scientific-approach-to-improving-model-performance)中讨论如何选择模型 hyperparameter。
-   如有可能，找一篇研究问题最接近当前任务的论文，复现论文中的模型作为起点。

### Choosing the optimizer

***概要：*** *从当前问题类型中最常用的 optimizer（优化器）入手。*

-   没有一种 optimizer 对所有类型的 machine learning 问题和 model architecture 都是最佳选择。单是[比较 optimizer 的性能就很困难](https://arxiv.org/abs/1910.05446)。
    🤖
-   我们建议优先使用成熟且常用的 optimizer，尤其是在启动新项目时。
    -   理想情况下，选择同类问题中使用最多的 optimizer。
-   准备好关注所选 optimizer 的 **\*****所有****\*** hyperparameter。
    -   hyperparameter 更多的 optimizer 可能需要投入更多调优工作才能找到最佳配置。
    -   在项目初期，这一点尤其重要。当时我们在寻找其他各种 hyperparameter（例如架构 hyperparameter）的最佳取值，同时将 optimizer 的 hyperparameter 视为[nuisance hyperparameter（为了公平比较其他设置而需要调优的超参数）](#identifying-scientific-nuisance-and-fixed-hyperparameters)。
    -   项目初期可能更适合选用较简单的 optimizer，例如固定 momentum（动量）的 SGD，或者固定 $\epsilon$、$\beta_{1}$ 和 $\beta_{2}$ 的 Adam，之后再换用适用范围更广的 optimizer。
-   我们偏好的成熟 optimizer 包括但不限于以下几种。
    -   [带 momentum 的 SGD](#what-are-the-update-rules-for-all-the-popular-optimization-algorithms)
        （我们喜欢 Nesterov 变体）
    -   [Adam 和 NAdam](#what-are-the-update-rules-for-all-the-popular-optimization-algorithms)的适用范围比带 momentum 的 SGD 更广。请注意，Adam 有 4 个可调 hyperparameter，[且每个都可能有影响](https://arxiv.org/abs/1910.05446)！
        -   参见[应该如何调整 Adam 的 hyperparameter？](#how-should-adams-hyperparameters-be-tuned)

### Choosing the batch size

***概要：*** *batch size（每个 batch 的样本数）决定训练速度，应避免通过调节它直接改善validation set 性能。理想的 batch size 往往是现有硬件支持的最大值。*

-   batch size 是决定*训练时长*和*计算资源消耗*的关键因素。
-   增大 batch size 通常可以缩短训练时长，由此带来的好处包括以下几点。
    -   可以在固定时限内更充分地调优 hyperparameter，有可能得到性能更好的最终模型。
    -   缩短开发周期，让新想法可以更频繁地得到验证。
-   增大 batch size 可能降低、增加或不改变资源消耗。
-   *不应*将 batch size 视为用于改善validation set 性能的可调 hyperparameter。
    -   只要所有 hyperparameter 都已充分调优（尤其是 learning rate［学习率］和 regularization［正则化］相关 hyperparameter），并且 training step（训练步）的数量足够，使用任意 batch size 应该都能达到相同的最终性能（参见 [Shallue et al. 2018](https://arxiv.org/abs/1811.03600)）。
    -   参见[为什么不应通过调节 batch size 直接提升validation set 性能？](#why-shouldnt-the-batch-size-be-tuned-to-directly-improve-validation-set-performance)

#### Determining the feasible batch sizes and estimating training throughput


<details><summary><em>[点击展开]</em></summary>

<br>

-   对于给定的模型和 optimizer，现有硬件通常支持一定范围内的 batch size，限制它的一般是 accelerator memory（加速器内存）。
-   如果不运行或至少编译完整的训练程序，往往很难计算哪些 batch size 可以装入内存。
-   最简单的办法通常是让训练任务分别采用不同的 batch size（例如按 2 的幂递增），各运行少量 training step，直到其中一个任务超出可用内存。
-   对于每个 batch size，都应训练足够长的时间，以便可靠地估算 *training throughput*（训练吞吐量）。

<p align="center">training throughput = (# examples processed per second)</p>

<p align="center">或等价地，估算<em>每步耗时</em>。</p>

<p align="center">time per step = (batch size) / (training throughput)</p>

-   加速器尚未饱和时，batch size 加倍，training throughput 应当也加倍或接近加倍。也就是说，随着 batch size 增大，每步耗时应当基本保持不变。
-   如果不符合这一规律，则 training pipeline（训练流水线）存在瓶颈，例如 I/O 或计算节点间的同步。此时可以考虑先诊断并解决瓶颈。
-   如果 training throughput 仅在某个 batch size 上限以内随 batch size 增大而提高，即使硬件支持更大的 batch size，也只应考虑这个上限以内的值。
    -   使用更大 batch size 的所有好处都以 training throughput 提升为前提。如果 throughput 没有提升，就修复瓶颈或采用较小的 batch size。
    -   **Gradient accumulation**（梯度累积）模拟硬件无法直接支持的更大 batch size，因而无法提高吞吐量。实际应用中通常应避免采用。
-   每次修改模型或 optimizer 后，可能都需要重复这些步骤。例如，另一种 model architecture 的内存占用可能允许更大的 batch size。

</details>

#### Choosing the batch size to minimize training time

<details><summary><em>[点击展开]</em></summary>

<br>


<p align="center">Training time = (time per step) x (total number of steps)</p>

-   在所有可行的 batch size 下，每步耗时往往可以视为近似恒定。这要求并行计算没有开销，且已经找出并解决所有训练瓶颈（如何找出瓶颈可参见[上一节](#determining-the-feasible-batch-sizes-and-estimating-training-throughput)）。实际上，增大 batch size 通常会带来一定开销。
-   随着 batch size 增大，达到固定性能目标所需的总步数通常会减少，前提是改变 batch size 时已重新调优所有相关的 hyperparameter（[Shallue et al. 2018](https://arxiv.org/abs/1811.03600)）。
    -   例如，batch size 加倍可能使所需的总步数减半，这称为 **perfect scaling**（理想缩放）。
    -   Perfect scaling 对 critical batch size（临界 batch size）以内的所有 batch size 成立。超过该临界值后，进一步增大 batch size 的收益会递减。
    -   最终，继续增大 batch size 不再减少所需的 training step，步数也始终不会因此增加。
-   因此，使训练时间最短的 batch size 通常是仍能减少所需 training step 数量的最大 batch size。
    -   这个 batch size 取决于数据集、模型和 optimizer。目前，面对每个新问题都仍须通过实验找到它，如何直接计算它尚无定论。 🤖
    -   比较不同 batch size 时，应区分 example budget（样本预算）或 [epoch](https://developers.google.com/machine-learning/glossary#epoch) budget（完整遍历训练数据的次数预算）与 step budget（步数预算）。前者在所有实验中固定呈现训练样本的总次数，后者在所有实验中固定 training step 数量。
        -   用 epoch budget比较 batch size 只能检验 perfect scaling 区间，即使更大的 batch size 仍有可能通过减少所需的 training step 来显著加快训练。
    -   现有硬件支持的最大 batch size 通常小于 critical batch size。因此，不做实验时，一条实用的经验是采用可行的最大 batch size。
-   如果增大 batch size 最终延长了训练时长，就没有必要这样做。

</details>

#### Choosing the batch size to minimize resource consumption

<details><summary><em>[点击展开]</em></summary>

<br>


-   增大 batch size 涉及两种资源成本。
    1.  *upfront costs*（前期成本），例如采购新硬件，或重写 training pipeline 以实现多 GPU 或多 TPU 训练。
    2.  *usage costs*（使用成本），例如计入团队资源预算的费用、云服务商收费，以及电费或维护费用。
-   如果增大 batch size 的前期成本较高，可以等项目更成熟、成本和收益更容易评估时再增大。实现 multi-host parallel training（多主机并行训练）程序可能会引入[程序错误](#considerations-for-multi-host-pipelines)和[不易察觉的问题](#batch-normalization-implementation-details)，所以从较简单的 pipeline 开始可能更合适。（但在早期需要开展大量调优实验时，大幅缩短训练时长也可能很有价值。）
-   我们把总使用成本称为“resource consumption”（资源消耗），其中可以包含多种不同的成本。资源消耗可分解如下。

<p align="center">Resource consumption = (resource consumption per step) x (total number of steps)</p>

-   增大 batch size 通常可以[减少总步数](#choosing-the-batch-size-to-minimize-training-time)。资源消耗会增加还是减少，取决于每步消耗如何变化。
    -   增大 batch size 可能*降低*资源消耗。例如，如果更大的 batch size 仍能在相同硬件上运行，而且每步耗时仅略有增加，那么步数减少带来的节省可能超过每步资源消耗的增量。
    -   增大 batch size 可能*不改变*资源消耗。例如，若 batch size 加倍后，所需步数减半、GPU 数量加倍，则以 GPU 小时计的总消耗不变。
    -   增大 batch size 可能*增加*资源消耗。例如，如果增大 batch size 需要升级硬件，每步消耗的增加可能超过步数减少带来的节省。

</details>

#### Changing the batch size requires re-tuning most hyperparameters

<details><summary><em>[点击展开]</em></summary>

<br>


-   大多数 hyperparameter 的最优取值对 batch size 很敏感。因此，改变 batch size 往往需要从头调优。
-   与 batch size 相互影响最强的是 optimizer 的 hyperparameter（例如 learning rate 和 momentum）与 regularization 的 hyperparameter。因此，最重要的是为每个 batch size 单独调优这些 hyperparameter。
-   项目开始时选择 batch size 要考虑这一点。如果之后需要换用其他 batch size，为新的 batch size 重新调优所有 hyperparameter 可能很困难，且耗时、昂贵。

</details>

#### How batch norm interacts with the batch size

<details><summary><em>[点击展开]</em></summary>

<br>


-   Batch normalization（批归一化，简称 batch norm）的情况较为复杂。一般来说，计算其统计量时，应使用与 gradient computation（梯度计算）不同的 batch size。详细讨论参见 [batch norm 一节](#batch-normalization-implementation-details)。

</details>

### Choosing the initial configuration

-   开始 hyperparameter tuning 之前，必须确定起点，包括（1）模型配置，例如层数，（2）optimizer 的 hyperparameter，例如 learning rate，以及（3）training step 的数量。
-   确定初始配置需要手动配置若干 training run（训练运行）并反复尝试。
-   我们的原则是找一套简单、相对快、资源消耗相对低，并且可以得到“合理”结果的配置。
    -   “简单”指尽量省去额外功能，之后随时可以加回来。即使这些功能以后证明有用，一开始就加入它们，也可能浪费时间调优无用功能，或者让不必要的复杂性固化下来。
        -   例如，先使用恒定的 learning rate，再添加复杂的 decay schedule（衰减调度）。
    -   选择训练速度快、尽量少消耗资源的初始配置，会大大提高 hyperparameter tuning 的效率。
        -   例如，从较小的模型开始。
    -   “合理”的性能取决于问题，但至少要求训练所得模型在 validation set 上的表现远优于随机猜测，即使它可能仍然差到不值得部署。
-   选择 training step 数量时，需要权衡以下两方面。
    -   增加 training step 可以提高性能，也让 hyperparameter tuning 更容易（参见 [Shallue et al. 2018](https://arxiv.org/abs/1811.03600)）。
    -   减少 training step 可以让每次 training run 更快、消耗更少资源，缩短实验轮次之间的等待时间，并支持并行开展更多实验，从而提高调优效率。此外，如果一开始就选择了不必要的较大步数预算，之后可能很难修改，例如 learning rate schedule（学习率调度）已经按这个步数调好时。

## A scientific approach to improving model performance

在本文中，machine learning 开发的最终目标是最大化部署后模型的效用。不同应用的开发流程有许多区别，例如时间长短、可用计算资源和模型类型，但通常可以用相同的基本步骤和原则处理各类问题。

以下建议建立在这些假设之上。

-   已有一套完整可运行的 training pipeline，以及一套可以取得合理结果的配置。
-   有足够算力开展有意义的调优实验，并能并行执行至少几个训练任务。

### The incremental tuning strategy

***概要：*** *从简单配置开始，随着对问题的理解加深，逐步改进。确保每项改进都有充分证据，以免增加不必要的复杂性。*

-   我们的最终目标是找到能最大化模型性能的配置。
    -   有时，我们希望在固定截止日期前尽可能改进模型，例如为了参加竞赛而提交模型。
    -   另一些情况下，我们希望长期持续改进模型，例如不断改进生产环境中的模型。
-   原则上，可以让算法自动搜索所有可能的配置以最大化性能，但实际操作中不可行。
    -   可能的配置空间极大，目前还没有足够成熟的算法能脱离人工指导高效搜索该空间。
-   大多数自动搜索算法依赖人工设计的 *search space*（搜索空间）来限定要搜索的配置集合，search space 的设计可能对结果有相当大的影响。
-   最大化性能最有效的方式是从简单配置开始，随着对问题的理解加深，逐步增加功能并做出改进。
    -   我们在每轮调优中使用自动搜索算法，并随着认识加深不断更新 search space。
-   随着探索推进，我们自然会找到越来越好的配置，当前的“最佳”模型也会随之改进。
    -   每次更新最佳配置时，我们称之为一次 *launch*（正式采用新配置），此时可能会实际发布生产模型，也可能不会。
    -   每次 launch 都要确认变更有充分证据支持，排除仅仅碰巧选中了一个表现出色的配置，以免给 training pipeline 增加不必要的复杂性。

我们的渐进式调优策略总体上会重复以下四个步骤。

1.  为下一轮实验确定一个范围合适的目标。
2.  设计并执行一组有助于实现该目标的实验。
3.  从实验结果中提取尽可能多的信息。
4.  考虑是否对新的最佳配置执行 launch。

本节其余部分将详细讨论这一策略。

### Exploration vs exploitation

***概要：*** *大多数时候，我们的首要目标是加深对问题的理解。*

-   很容易认为，我们会把大部分时间用于尽可能提高模型在 validation set 上的性能。但实践中，我们把大部分时间花在理解问题上，只有相对少的时间用于直接压低 validation error（验证误差）。
    -   也就是说，我们把大部分时间用于 exploration（探索，即理解调优问题），只有一小部分用于 exploitation（利用，即直接追求验证集表现）。
-   从长远看，要最大化最终性能，理解问题至关重要。将加深理解置于短期收益之上，可以帮助我们做到以下几点。
    -   避免对不必要的改动执行 launch，因为这些改动可能只是碰巧出现在此前表现良好的 training run 中。
    -   找出 validation error 对哪些 hyperparameter 最敏感、哪些 hyperparameter 的相互作用最强而需要一起重新调优，以及哪些 hyperparameter 对其他变动相对不敏感，可以在后续实验中固定。
    -   提出可以尝试的新功能。例如，有 overfitting（过拟合）问题时，可以尝试新的 regularizer（正则化机制）。
    -   找出没有帮助的功能并去掉，从而降低后续实验的复杂性。
    -   识别 hyperparameter tuning 带来的改进可能已经趋于饱和的情形。
    -   围绕最优值缩小 search space，提高调优效率。
-   最终决定集中压低 validation error 时，即使实验未能充分揭示调优问题的结构，也可以只关注 validation error。

### Choosing the goal for the next round of experiments

***概要：*** *每轮实验都应有明确的目标，且范围要足够小，让实验能够切实推进该目标。*

-   每轮实验都应有明确的目标，且范围要足够小，让实验能够切实推进该目标。如果尝试一次加入多项功能或回答多个问题，我们可能无法区分每一项对结果的影响。
-   例如，可以设定下列目标。
    -   尝试可能改进 pipeline 的做法，例如采用新的 regularizer 或 preprocessing（预处理）方式。
    -   了解某个模型 hyperparameter 的影响，例如 activation function。
    -   直接最小化 validation error。

### Designing the next round of experiments

***概要：*** *根据实验目标，确定哪些是 scientific hyperparameter（用于衡量其影响的超参数）、nuisance hyperparameter 和 fixed hyperparameter（保持取值固定的超参数）。设计一系列 study（研究实验组），在分别优化 nuisance hyperparameter 的同时，比较 scientific hyperparameter 的不同取值。为 nuisance hyperparameter 选择 search space 时，兼顾资源成本和科研价值。*

#### Identifying scientific, nuisance, and fixed hyperparameters

<details><summary><em>[点击展开]</em></summary>

<br>

-   给定目标后，每个 hyperparameter 都属于以下一类：**scientific hyperparameter**、**nuisance hyperparameter** 或 **fixed hyperparameter**。
    -   Scientific hyperparameter 是我们要衡量其对模型性能影响的 hyperparameter。
    -   Nuisance hyperparameter 是为了公平比较 scientific hyperparameter 的不同取值而必须调优的 hyperparameter。这类似于统计学中的 [nuisance parameter（干扰参数）](https://en.wikipedia.org/wiki/Nuisance_parameter)。
    -   Fixed hyperparameter 在当前这轮实验中保持取值固定。在比较 scientific hyperparameter 的不同取值时，这些 hyperparameter 无须改变，或者我们不希望它们改变。
        -   在一组实验中固定某些 hyperparameter 时，必须接受实验结论可能不适用于这些 hyperparameter 采用其他取值的情况。也就是说，fixed hyperparameter 限定了实验结论的适用范围。
-   例如，如果目标是“确定增加隐藏层数量能否降低 validation error”，那么隐藏层数量就是 scientific hyperparameter。
    -   learning rate 是 nuisance hyperparameter，因为只有针对每个隐藏层数量分别调优 learning rate，才能公平比较隐藏层数量不同的模型（最优 learning rate 通常取决于 model architecture）。
    -   如果先前的实验已表明，最佳 activation function 的选择对模型深度不敏感，或者我们愿意将关于隐藏层数量的结论限定在当前 activation function 上，就可以把 activation function 当作 fixed hyperparameter。如果愿意针对每个隐藏层数量分别调优 activation function，也可以把它当作 nuisance hyperparameter。
-   同一个 hyperparameter 究竟属于 scientific hyperparameter、nuisance hyperparameter 还是 fixed hyperparameter，取决于实验目标。
    -   例如，activation function 的选择可以是 scientific hyperparameter（对当前问题，ReLU 和 tanh 哪个更合适？）、nuisance hyperparameter（允许采用多种 activation function 时，最佳的 5 层模型是否优于最佳的 6 层模型？）或 fixed hyperparameter（在使用 ReLU 的网络中，在某一位置加入 batch normalization 是否有帮助？）。
-   设计新一轮实验时，首先根据实验目标确定 scientific hyperparameter。
    -   这一阶段将其他所有 hyperparameter 都视为 nuisance hyperparameter。
-   接着，将其中一些 nuisance hyperparameter 转为 fixed hyperparameter。
    -   如果资源不受限，我们会保留所有非 scientific hyperparameter 作为 nuisance hyperparameter，以免实验结论受到固定取值的限制。
    -   然而，尝试调优的 nuisance hyperparameter 越多，就越可能无法针对每个 scientific hyperparameter 配置充分调优这些参数，最后得出错误的实验结论。
        -   如[下文](#striking-a-balance-between-informative-and-affordable-experiments)所述，可以通过增加计算预算来降低这种风险，但可用资源的上限往往低于调优全部非 scientific hyperparameter 所需的预算。
    -   当我们判断固定一个 nuisance hyperparameter 所引入的适用范围限制，比将它纳入调优的成本更容易接受时，就将它转为 fixed hyperparameter。
        -   nuisance hyperparameter 与 scientific hyperparameter 的相互作用越强，固定其取值造成的影响就越大。例如，weight decay（权重衰减）强度的最佳值通常取决于模型大小。因此，在单一的 weight decay 强度下比较不同大小的模型，很难获得有价值的认识。
-   虽然每个 hyperparameter 的分类取决于实验目标，但对某些类别有以下经验判断。
    -   在 optimizer 的各项 hyperparameter（例如 learning rate、momentum、learning rate schedule 的参数和 Adam 的 beta 参数）中，至少有一部分会是 nuisance hyperparameter，因为它们往往与其他改动的相互作用最强。
        -   它们很少作为 scientific hyperparameter，因为“当前 pipeline 的最佳 learning rate 是多少？”这类目标难以带来深入认识。下一次改动 pipeline 时，最佳取值很可能就会变化。
        -   有时受资源限制，或者有特别充分的证据表明某些参数不会与 scientific hyperparameter 相互作用，我们可能会固定这些参数。不过，一般应假设必须针对 scientific hyperparameter 的不同设置分别调优 optimizer 的 hyperparameter，才能做出公平比较，因此不应固定其取值。
            -   此外，我们没有*先验*理由偏好某个 optimizer 的 hyperparameter 取值。例如，这些取值通常不会影响前向传播或梯度计算的成本。
    -   *选用哪种* optimizer 通常属于 scientific hyperparameter 或 fixed hyperparameter。
        -   如果实验目标涉及公平比较两个或更多不同的 optimizer，例如“确定在给定步数下哪种 optimizer 能得到最低的 validation error”，则 optimizer 的选择是 scientific hyperparameter。
        -   出于多种原因，我们也可能将其设为 fixed hyperparameter，包括（1）此前的实验使我们相信，当前问题的最佳 optimizer 对现有 scientific hyperparameter 不敏感；和/或（2）这种 optimizer 的 training curve（训练曲线）更容易解读，所以我们倾向用它比较 scientific hyperparameter 的不同取值；和/或（3）这种 optimizer 比其他选项占用的内存更少，所以我们倾向使用它。
    -   regularization 方法引入的 hyperparameter 通常是 nuisance hyperparameter，而是否采用该 regularization 方法属于 scientific hyperparameter 或 fixed hyperparameter。
        -   例如，dropout（训练时随机将部分 activation（激活值）置零）会增加代码复杂性。决定是否采用它时，可以把“不使用 dropout”与“使用 dropout”的选择设为 scientific hyperparameter，把 dropout rate 设为 nuisance hyperparameter。
            -   如果根据本轮实验决定在 pipeline 中加入 dropout，dropout rate 就会成为后续实验中的 nuisance hyperparameter。
    -   架构相关的 hyperparameter 通常是 scientific hyperparameter 或 fixed hyperparameter，因为架构改动可能影响推理服务和训练的成本、延迟与内存需求。
        -   例如，层数通常是 scientific hyperparameter 或 fixed hyperparameter，因为它往往会显著影响训练速度和内存使用量。
-   某些情况下，哪些 hyperparameter 属于 nuisance hyperparameter 或 fixed hyperparameter，取决于 scientific hyperparameter 的取值。
    -   例如，假设我们试图确定 Nesterov momentum 和 Adam 中哪种 optimizer 的 validation error 最低。scientific hyperparameter 是 `optimizer`，取值为 `{"Nesterov_momentum", "Adam"}`。`optimizer="Nesterov_momentum"` 会引入 nuisance hyperparameter 或 fixed hyperparameter `{learning_rate, momentum}`，而 `optimizer="Adam"` 会引入 nuisance hyperparameter 或 fixed hyperparameter `{learning_rate, beta1, beta2, epsilon}`。
    -   仅在 scientific hyperparameter 取特定值时才存在的 hyperparameter 称为 **conditional hyperparameter**（条件超参数）。
    -   即使两个 conditional hyperparameter 同名，也不能假定它们相同。在上例中，名为 `learning_rate` 的 conditional hyperparameter 在 `optimizer="Nesterov_momentum"` 和 `optimizer="Adam"` 下是*不同的* hyperparameter。它在两种算法中的作用相似但并不完全相同，而在两种 optimizer 中表现良好的取值范围通常相差几个数量级。

</details>

#### Creating a set of studies

<details><summary><em>[点击展开]</em></summary>

<br>


-   确定 scientific hyperparameter 和 nuisance hyperparameter 后，设计一个或一系列 study 来推进实验目标。
    -   一个 study 规定要运行的一组 hyperparameter 配置，用于后续分析。每种配置称为一个 trial（一次试验）。
    -   创建 study 通常要确定哪些 hyperparameter 会在 trial 间变化、这些 hyperparameter 可以取哪些值（即 search space）、要运行多少个 trial，以及用哪种自动搜索算法从 search space 中采样相应数量的 trial。也可以手动指定一组 hyperparameter 配置来创建 study。
-   这些 study 的目的是用不同的 scientific hyperparameter 取值运行 pipeline，同时 **“通过优化消除 nuisance hyperparameter 的影响”** （也称为“对 nuisance hyperparameter 进行优化”），使 scientific hyperparameter 各取值之间的比较尽可能公平。
-   在最简单的情况下，为每种 scientific hyperparameter 配置单独创建一个 study，并在每个 study 中调优 nuisance hyperparameter。
    -   例如，如果目标是从 Nesterov momentum 和 Adam 中选出最佳 optimizer，可以创建一个 study，设定 `optimizer="Nesterov_momentum"`，nuisance hyperparameter 为 `{learning_rate, momentum}`。再创建另一个 study，设定 `optimizer="Adam"`，nuisance hyperparameter 为 `{learning_rate,
        beta1, beta2, epsilon}`。从每个 study 中选出表现最佳 trial，然后比较两个 optimizer。
    -   可以使用任何无梯度优化算法来调优 nuisance hyperparameter，包括 Bayesian optimization（贝叶斯优化）或 evolutionary algorithm（进化算法）等方法。不过，[我们更倾向于](#why-use-quasi-random-search-instead-of-more-sophisticated-black-box-optimization-algorithms-during-the-exploration-phase-of-tuning)在调优的 [exploration 阶段](#exploration-vs-exploitation)采用 quasi-random search（准随机搜索），因为它在这一场景中有多种优势。[exploration 结束后](#after-exploration-concludes)，如果可以使用先进的 Bayesian optimization 软件，我们会优先选择它。
-   在更复杂的情况下，如果要比较的 scientific hyperparameter 取值较多，难以建立那么多独立的 study，就可以把 scientific hyperparameter 与 nuisance hyperparameter 放入同一个 search space，并使用搜索算法在单个 study 中同时采样*两类* hyperparameter 的取值。
    -   采用这个做法时，conditional hyperparameter 可能会造成困难。如果 scientific hyperparameter 在不同取值下对应的 nuisance hyperparameter 集合不一致，就很难定义统一的 search space。
    -   在这种情况下，我们会[更倾向于](#why-use-quasi-random-search-instead-of-more-sophisticated-black-box-optimization-algorithms-during-the-exploration-phase-of-tuning)使用 quasi-random search，而非更复杂的 black-box optimization（黑盒优化）工具，因为 quasi-random search 能保证 scientific hyperparameter 的各个取值得到相对均匀的采样。无论采用哪种搜索算法，都必须设法确保它均匀地搜索 scientific hyperparameter。

</details>

#### Striking a balance between informative and affordable experiments

<details><summary><em>[点击展开]</em></summary>

<br>


-   设计一个或一系列 study 时，要用有限的预算尽量满足以下三个要求。
    1.  比较足够多的 scientific hyperparameter 取值。
    2.  在足够大的 search space 中调优 nuisance hyperparameter。
    3.  以足够高的密度采样 nuisance hyperparameter 的 search space。
-   这三项做得越好，就越能从实验中加深对问题的理解。
    -   比较尽可能多的 scientific hyperparameter 取值，可以扩大实验结论的适用范围。
    -   纳入尽可能多的 nuisance hyperparameter，并让每个 nuisance hyperparameter 的取值范围尽可能宽，可以更有把握地认为：对于每种 scientific hyperparameter 配置，search space 中都**存在**一组良好的 nuisance hyperparameter 取值。
        -   否则，nuisance hyperparameter 的某些未搜索区域，可能包含适合特定 scientific hyperparameter 取值的更佳配置，从而导致比较不公平。
    -   尽可能密集地采样 nuisance hyperparameter 的 search space，可以让我们更有把握地认为，搜索过程会找到 search space 中存在的良好 nuisance hyperparameter 设置。
        -   否则，某些 scientific hyperparameter 取值可能仅仅因为运气好，采到了更好的 nuisance hyperparameter 取值，从而导致比较不公平。
-   要改进这三个方面中的*任何一个*，都需要增加 trial 数量并因此增加资源成本，或者设法从其他方面节省资源。
    -   每个问题都有其特点和算力限制，如何在这三项要求之间分配资源，需要一定的领域知识。
    -   完成 study 后，总要判断 nuisance hyperparameter 是否调优得足够充分，即搜索空间是否够大、搜索是否够深入，从而判断能否公平比较 scientific hyperparameter（详见[下文](#extracting-insight-from-experimental-results)）。

</details>

### Extracting insight from experimental results

***概要：*** *除了努力实现各组实验原有的科研目标，还应逐项核查其他问题。发现问题时，修改实验并重新运行。*

-   每组实验都有特定目标，最终需要评估实验为该目标提供了哪些证据。
    -   不过，提出合适的问题，往往可以发现一些必须先解决的问题，否则给定的一组实验很难推进其原有目标。
        -   如果不提出这些核查问题，可能会得出错误结论。
    -   运行实验可能需要较大开销，因此也应尽量从每组实验中提取其他有用信息，即使这些信息与当前目标无直接关系。
-   在分析一组实验以推进其原有目标前，还应问以下问题。
    -   [search space 是否足够大？](#identifying-bad-search-space-boundaries)
        -   如果 study 中最佳点在一个或多个维度上接近 search space 的边界，搜索范围可能不够广。此时应扩大 search space，再运行一个 study。
    -   [是否从 search space 中采样了足够多的点？](#not-sampling-enough-points-in-the-search-space)
        -   如果点数不足，应运行更多点，或缩小调优目标。
    -   每个 study 中有多大比例的 trial **不可行**，也就是发散、loss 极差，或者违反隐含约束而根本无法运行？
        -   如果 study 中很大比例的点都**不可行**，应尝试调整 search space，避免采到这些点。有时需要对 search space 做 reparameterization（重新参数化）。
        -   有时，大量不可行的点可能表明训练代码存在 bug。
    -   [模型是否存在优化问题？](#how-can-optimization-failures-be-debugged-and-mitigated)
    -   [从表现最佳的几个 trial 的 training curve 可以了解到什么？](#examining-the-training-curves)
        -   例如，表现最佳 trial 的 training curve 是否呈现出有害的 overfitting？
-   如有必要，根据上述问题的答案完善最近的 study 或一组 study，例如改进 search space、增加 trial 的采样数量，或采取其他纠正措施。
-   回答上述问题后，就可以评估实验为原有目标提供了哪些证据，例如[判断一项改动是否有帮助](#detecting-whether-a-change-is-useful-with-isolation-plots)。

#### Identifying bad search space boundaries

<details><summary><em>[点击展开]</em></summary>

<br>


-   如果从 search space 中采到的最佳点靠近其边界，该 search space 就值得检查。沿该方向扩大搜索范围，可能会找到表现更好的点。
-   为检查 search space 的边界，我们会将已完成的 trial 绘成 **basic hyperparameter axis plot**（以单个超参数为横轴的基础图）。图上展示验证目标值随某个 hyperparameter（例如 learning rate）的变化，每个点对应一个 trial。
    -   每个 trial 的验证目标值通常应采用其在训练过程中达到的最佳值。

<p align="center" id="figure-1">
    <img src="https://raw.githubusercontent.com/google-research/tuning_playbook/main/assets/bad_search_space.png" width="49%" alt="Example of bad search space boundaries">
<img src="https://raw.githubusercontent.com/google-research/tuning_playbook/main/assets/good_search_space.png" width="49%" alt="Example of good search space boundaries">
</p>

<p align="center"><b>图 1：</b> 不合理和可接受的 search space 边界示例。</p>

-   [图 1](#figure-1)展示了误差率（越低越好）随初始 learning rate 的变化。
-   如果表现最佳的点集中在 search space 某个维度的边缘，可能需要扩展边界，直到观测到的最佳点远离边界。
-   一个 study 往往含有“不可行”的 trial，其结果发散或很差（上图以红色叉号标记）。
    -   如果所有 learning rate 高于某个阈值的 trial 都不可行，且表现最佳 trial 的 learning rate 处在该区域的边缘，模型[可能存在稳定性问题，导致无法使用更高的 learning rate](#how-can-optimization-failures-be-debugged-and-mitigated)。

</details>

#### Not sampling enough points in the search space

<details><summary><em>[点击展开]</em></summary>

<br>


-   一般而言，[很难判断](#how-many-trials-are-needed-to-get-good-results-with-quasi-random-search) search space 的采样密度是否足够。 🤖
-   运行更多 trial 当然更好，但显然会增加成本。
-   由于很难判断采样何时足够，我们通常在预算范围内尽量采样，通过反复查看各种 hyperparameter axis plot，估计落在 search space 中表现良好区域的点数，再据此校准自己的直觉判断。

</details>

#### Examining the training curves

<details><summary><em>[点击展开]</em></summary>

<br>


***概要：*** *查看 training curve 能轻松识别常见的失败模式，并帮助确定后续行动的优先级。*

-   虽然许多实验的主要目标只要求考虑每个 trial 的 validation error，但把每个 trial 简化为单个数值时必须谨慎，因为这样可能掩盖过程中的重要细节。
-   对每个 study，我们总会查看至少几个最佳 trial 的 **training curve**，即在整个训练过程中，以 training step 为横轴绘制的 training error（训练误差）和 validation error。
-   即使实验的主要目标不需要这些信息，查看 training curve 仍是识别常见失败模式的简便途径，可以帮助确定后续行动的优先级。
-   查看 training curve 时，我们关心以下问题。
-   是否有 trial 出现**有害的 overfitting？**
    -   如果 validation error 在训练的某个时刻开始*上升*，就出现了有害的 overfitting。
    -   如果我们为 scientific hyperparameter 的每种设置选择“最佳”trial，以消除 nuisance hyperparameter 的影响，那么对于参与比较的每种设置，*至少*要检查对应的最佳 trial 是否有有害的 overfitting。
        -   如果任一最佳 trial 出现有害的 overfitting，我们通常会先引入更多 regularization 方法和/或更充分地调优现有 regularization 参数，重新运行实验，再比较 scientific hyperparameter 的取值。
            -   如果 scientific hyperparameter 本身就包含 regularization 参数，这个做法可能不适用，因为较弱的 regularization 设置导致有害的 overfitting 并不意外。
        -   常用的 regularization 方法通常很容易减少 overfitting，且额外的代码复杂度或计算量很小，例如 dropout、label smoothing（标签平滑）和 weight decay。因此，在下一轮实验加入其中一种或几种，通常不会遇到太大困难。
        -   例如，scientific hyperparameter 是“隐藏层数量”，且隐藏层最多的配置下表现最佳 trial 出现了有害的 overfitting。通常，我们会优先尝试加入更多 regularization 后重新运行，再决定是否减少隐藏层。
        -   即使所有“最佳”trial 都没有出现有害的 overfitting，*任何一个* trial 中出现这种情况，仍可能意味着有问题。
            -   选择最佳 trial 时，出现有害 overfitting 的配置处于劣势，未出现该问题的配置更容易被选中。也就是说，这一步会偏向 regularization 较强的配置。
            -   不过，任何使训练变差的因素都可能起到 regularizer 的作用，即使采用它时并没有这个目的。例如，较小的 learning rate 会妨碍优化过程，因而可能起到 regularization 作用，但我们通常不会用这种方式选择 learning rate。
            -   因此，必须意识到，在为 scientific hyperparameter 的每种设置选择“最佳”trial 时，选择过程可能偏向某些 scientific hyperparameter 或 nuisance hyperparameter 的“不良”取值。
-   在训练后期，training error 或 validation error 在相邻步之间是否有较大波动？
    -   如果有，可能会影响我们比较 scientific hyperparameter 不同取值的能力，因为每个 trial 可能碰巧结束在误差较低或较高的一步。也可能影响在生产中复现最佳 trial 的结果，因为生产模型可能不会结束在 study 中同一个误差碰巧较低的步上。
    -   相邻步之间出现波动，最可能的原因是 batch variance（每个 batch 从 training set（训练集）随机抽取样本所造成的方差）、validation set 较小，以及在训练后期使用过高的 learning rate。
    -   可以尝试增大 batch size、取得更多验证数据、使用 learning rate decay（学习率衰减）或使用 Polyak averaging（对训练过程中的参数取平均）。
-   在训练结束时，trial 的表现是否仍在改善？
    -   如果是，就表明当前处于 [compute-bound 状态](#determining-the-number-of-steps-for-each-training-run)，[增加 training step 数量](#Deciding-how-long-to-train-when-training-is-compute-bound)或改变 learning rate schedule 可能会有帮助。
-   模型在 training set 和 validation set 上的性能是否早在最后一个 training step 之前就已饱和？
    -   如果是，就表明当前[未处于 compute-bound 状态](#determining-the-number-of-steps-for-each-training-run)，可能可以[减少 training step 数量](#deciding-how-long-to-train-when-training-is-not-compute-bound)。
-   查看 training curve 还可能发现许多无法一一列举的现象。例如，训练过程中 training loss（训练损失）*上升*，通常表明 training pipeline 中存在 bug。

</details>

#### Detecting whether a change is useful with isolation plots

<details><summary><em>[点击展开]</em></summary>

<br>


<p align="center" id="figure-2">
<img src="https://raw.githubusercontent.com/google-research/tuning_playbook/main/assets/isolation_plot.png" width="49%" alt="Isolation plot that investigates the best value of weight decay for ResNet-50
trained on ImageNet.">
</p>

<p align="center"><b>图 2：</b> 用 isolation plot 分析在 ImageNet 上训练 ResNet-50 时 weight decay 的最佳取值。</p>

-   一组实验的目标通常是比较某个 scientific hyperparameter 的不同取值。
    -   例如，我们可能想确定 weight decay 取什么值能使 validation error 最低。
-   **Isolation plot**（在调优其他超参数后比较目标超参数各取值的图）是 basic hyperparameter axis plot 的一种特殊形式。Isolation plot 上的每个点表示调优部分或全部 nuisance hyperparameter 时取得的*最佳* trial 的性能。
    -   也就是说，图上展示的是“通过优化消除 nuisance hyperparameter 的影响”之后的模型性能。
-   Isolation plot 让我们更容易在可比条件下比较 scientific hyperparameter 的不同取值。
-   例如，[图 2](#figure-2)展示了用特定配置在 ImageNet 上训练 ResNet-50 时，哪一个 weight decay 取值可带来最佳验证性能。
    -   如果目标是判断是否应该使用 weight decay，就将图上的最佳点和不使用 weight decay 的 baseline（基线）比较。为保证公平，baseline 的 learning rate 也应调优到同等充分的程度。
-   如果数据来自 quasi-random search 或 random search（随机搜索），且 isolation plot 要分析的是连续 hyperparameter，可以把 basic hyperparameter axis plot 中的横轴取值划分为若干区间，选取每个区间对应的垂直切片中表现最佳 trial，以得到近似的 isolation plot。

</details>

#### Automate generically useful plots

<details><summary><em>[点击展开]</em></summary>

<br>

-   生成图表所需的工作越多，我们就越难以按应有的频率查看它们。因此，应该设置基础设施，尽可能自动生成这些图表。
-   至少应对实验中所有会变化的 hyperparameter 自动生成 basic hyperparameter axis plot。
-   此外，我们会为所有 trial 自动绘制 training curve，并让每个 study 中表现最佳的几个 trial 及其 training curve 尽可能容易找到和查看。
-   还可以加入许多其他有用的图表和可视化。上述图表适合作为起点。用 Geoffrey Hinton 的意思来说，“每画一张新的图，就会有新的收获。”

</details>

### Determining whether to adopt a training pipeline change or hyperparameter configuration

***概要：*** *在决定是否改动模型或训练流程、或在今后采用新的 hyperparameter 配置时，需要留意结果波动的不同来源。*

-   在尝试改进模型时，我们可能看到某个候选改动起初比当前配置取得更低的 validation error，但重复实验后发现优势并不稳定。粗略来说，造成这类结果不一致的主要波动来源可分为以下几类。
    -   **Training procedure variance**、**retrain variance** 或 **trial variance**（训练过程方差、重训方差或试验方差），指使用相同 hyperparameter、不同 random seed（随机种子）的 training run 之间的结果波动。
        -   例如，不同的随机初始化、training data 的打乱顺序、dropout mask、data augmentation（数据增强）操作的组合方式，以及并行算术运算的顺序，都可能导致 trial variance。
    -   **Hyperparameter search variance** 或 **study variance**（超参数搜索方差或实验组方差），指选择 hyperparameter 的过程引起的结果波动。
        -   例如，在特定 search space 上重复同一个实验，但对 quasi-random search 使用两个不同的 seed，最终可能选出不同的 hyperparameter 取值。
    -   **Data collection and sampling variance**（数据收集和采样方差），指随机划分 training data、validation data 和 test data 所产生的方差，以及更广义上由 training data 生成过程造成的方差。
-   可以用严谨的统计检验比较在有限 validation set 上估计的 validation error rate。不过，在两个使用同一组 hyperparameter 设置的已训练模型之间，单是 trial variance 就经常足以造成统计显著的差异。
-   当我们试图得出可以推广到 hyperparameter 空间中单个配置点之外的结论时，尤其需要关注 study variance。
    -   Study variance 取决于 trial 数量和 search space。我们见过它大于 trial variance 的情况，也见过它远小于 trial variance 的情况。
-   因此，在采用某项候选改动前，可以考虑将最佳 trial 运行 N 次，以估计不同 training run 之间的 trial variance。
    -   通常只有在 pipeline 发生重大改动后，才需要重新估计 trial variance，但有些应用可能需要更及时的估计。
    -   另一些应用中，估计 trial variance 的成本太高，可能不值得做。
-   我们最终只希望采用确实有收益的改动（包括新的 hyperparameter 配置），同时也无须要求完全确定改动有益。
-   因此，在尽可能考虑新配置点和 baseline 各自的 retrain variance 后，如果新的 hyperparameter 配置点或其他改动优于 baseline，通常就应将其作为后续比较的新 baseline。
    -   只有改动带来的收益超过它增加的复杂性时，才应采用。

### After exploration concludes

***概要：*** *在找到合适的 search space，并确定究竟需要调优哪些 hyperparameter 后，Bayesian optimization 工具就很值得采用。*

-   在某个阶段，工作重点将从进一步理解调优问题，转移到选出一个最佳配置，供 launch 或其他用途使用。
-   到这个阶段，应已有一个经完善的 search space，足以覆盖观测到的最佳 trial 周围的局部区域，并且已经过充分采样。
-   Exploration 应已找出最需要调优的 hyperparameter，以及合理的取值范围。根据这些信息，可以为最后的自动调优 study 构建 search space，并使用尽可能多的调优预算。
-   此时已不再以尽可能深入地理解调优问题为目标，所以 [quasi-random search 的许多优势](#why-use-quasi-random-search-instead-of-more-sophisticated-black-box-optimization-algorithms-during-the-exploration-phase-of-tuning)不再适用，应使用 Bayesian optimization 工具自动寻找最佳 hyperparameter 配置。
    -   [Open-Source Vizier](https://github.com/google/vizier) 实现了多种用于调优 machine learning 模型的复杂算法，包括 Bayesian optimization 算法。
    -   如果 search space 中有相当一部分点会发散，即 training loss 为 NaN，或甚至比平均值差出多个标准差，就应使用能正确处理发散 trial 的 black-box optimization 工具（[Bayesian Optimization with Unknown Constraints](https://arxiv.org/abs/1403.5607)给出了一种出色的处理方法）。[Open-Source Vizier](https://github.com/google/vizier) 通过将 trial 标记为不可行来支持发散点，但是否采用我们偏好的 [Gelbart et al.](https://arxiv.org/abs/1403.5607) 方法，取决于其配置。
-   此时也应考虑检查模型在 test set（测试集）上的性能。
    -   原则上，甚至可以把 validation set 合并到 training set，再使用 Bayesian optimization 找到的最佳配置重新训练。只有该特定 workload（训练任务）以后不会再有 launch 时，例如一次性的 Kaggle 竞赛，才适合这样做。

## Determining the number of steps for each training run

-   工作负载可分为两类，分别是 compute-bound（受算力限制）和非 compute-bound。
-   训练处于 **compute-bound** 状态时，限制因素是我们愿意等待多久。训练数据量及其他因素在这种情况下并不构成限制。
    -   这时，如果能设法延长训练或提高训练效率，training loss 应该会下降。经过适当调优，validation loss 也应该有所改善。
    -   换句话说，*加快*训练就相当于*改善*训练，而“最优”的训练时长始终是“在可承受的范围内尽可能长”。
    -   即使工作负载受算力限制，也可以通过延长或加快训练以外的方式改善结果。
-   训练处于 **非 compute-bound** 状态时，我们可以按需要延长训练。训练到一定程度后，继续训练的收益很小，甚至可能出现严重的 overfitting（过拟合）。
    -   这时，training loss 应该能够降到很低。在此之后，继续训练可能略微降低 training loss，却很难实质性地降低 validation loss。
    -   尤其是训练处于非 compute-bound 状态时，更宽裕的训练时间预算可以降低调优难度，对调整 learning rate decay schedule（learning rate 衰减日程）尤其如此，因为这种日程与训练预算的相互影响很大。
        -   换句话说，如果训练时间预算十分紧张，可能需要把 learning rate decay schedule 调得非常精确，才能获得较低的错误率。
-   无论工作负载是否为 compute-bound，增大不同 batch 之间的 gradient variance（梯度方差）的方法通常会使训练进展变慢，因此达到指定 validation loss 可能需要更多 training step。下列做法可能导致较高的 gradient variance：
    -   使用较小的 batch size
    -   加入 data augmentation（数据增强）
    -   加入某些类型的 regularization（例如 dropout）

### Deciding how long to train when training is *not* compute-bound

-   我们的主要目标是让训练持续得足够久，使模型达到尽可能好的结果，同时避免浪费过多 training step。
-   拿不准时，可以适当延长训练。只要正确地在训练结束后回溯选择最优 checkpoint（训练状态存档），并且 checkpoint 保存得足够频繁，延长训练就不会让性能变差。
-   切勿在同一个 study（由多次 trial 组成的一组实验）中调优 `max_train_steps`。选定一个值，并用于所有 trial（单次实验）。将每个 trial 通过回溯选择 checkpoint 得到的 training step 绘制出来，再据此调整 `max_train_steps`。
    -   例如，如果最优 step 总是出现在训练前 10% 的阶段，说明最大步数设得过高。
    -   如果最优 step 始终出现在训练最后 25% 的阶段，延长训练并重新调优 decay schedule 可能有所帮助。
-   当 model architecture 或数据发生变化时（例如加入 data augmentation），理想的 training step 数量也可能改变。
-   下面介绍如何依据使用恒定 learning rate “完美拟合” training set（训练集）所需的步数，为 `max_train_steps` 选一个初始候选值。
    -   这里的“完美拟合 training set”只是一个非正式的说法，表示 training loss 已经很低，并无精确的数学定义。
        -   例如，使用 log loss（对数损失）训练且没有 regularization 项时，随着网络权重持续增大、模型对 training set 预测的置信度越来越高，training loss 可能持续缓慢下降，直至达到浮点表示的极限。在这种情况下，可以把 training set 上的分类错误率降为零前后视为模型已“完美拟合” training set。
    -   如果训练过程中的 gradient noise（梯度噪声）增大，前面选出的 `max_train_steps` 初始值可能需要提高。
        -   例如，在训练中加入 data augmentation，或者引入 dropout 等 regularization 方法。
    -   如果训练过程得到改善，可能可以减小 `max_train_steps`。
        -   例如，optimizer 或 learning rate schedule 调得更好。

#### Algorithm for picking an initial candidate for max_train_steps using a learning rate sweep

<details><summary><em>[点击展开]</em></summary>

<br>

-   此方法假设使用恒定 learning rate 的 schedule 就能“完美”拟合 training set。
-   如果能够完美拟合整个 training set，就一定存在一个能实现这一点的配置，其中 `max_train_steps` 有某个取值。找到任意一个这样的配置，把它的 `max_train_steps` 用作起始值 `N`。
-   不使用 data augmentation 和 regularization，对恒定 learning rate 做一次 sweep（遍历候选值，即针对 learning rate 做 grid search），每个 trial 都训练 `N` 步。
-   sweep 中最快达到完美训练性能的 trial 所需的步数，就是对 `max_train_steps` 的初始估计。
-   **注意：** 不合适的 search space 容易让我们得出误导自己的结论。
    -   例如，如果一个 study 中所有的 learning rate 都过小，我们可能误以为需要非常大的 `max_train_steps`。
    -   至少应检查 study 中的最优 learning rate 是否落在 search space 的边界上。

</details>

### Deciding how long to train when training is compute-bound

-   在某些情况下，training loss 可以一直下降，最终的限制来自我们的等待意愿和计算资源。
-   如果 training loss（甚至 validation loss）一直在改善，是否应该始终尽可能延长训练？这要视情况而定。
    -   多做一些短实验可能让调优更有效，再把最长的“正式训练时长”留给有望上线的模型。
    -   当 trial 的训练时长接近我们能等待的上限时，调优实验的结论更适用于潜在的上线候选模型，但能完成的实验更少。
    -   只训练到正式训练时长的约 10%，可能就能回答许多问题。不过，这个时长下的结论到了正式训练时长的 20% 时就可能不再成立，更不用说 100%。
-   一种合理的做法是分多轮调优，并在每一轮提高单个 trial 的 training step 上限。
    -   轮数可以自行决定，通常 1–3 轮最实际。
    -   尽量用周转很快的 trial 加深对问题的理解，同时在调优的充分程度与结论对最终最长 training run 的适用程度之间做权衡。
    -   在某个单次 trial 时限下取得有用发现之后，可以延长训练时间继续调优，并视需要重新验证从较短 training run 中得出的结论。
-   作为起点，我们建议做两轮调优：
    -   第 1 轮用较短的 training run 寻找合适的模型和 optimizer hyperparameter。
    -   第 2 轮选取表现良好的 hyperparameter 组合，做极少数长时间 training run，得到最终模型。
-   从 `Round i` &rarr; `Round i+1` 时，最大的问题是如何调整 learning rate decay schedule。
    -   轮次之间调整 learning rate schedule 时，一个常见错误是让所有新增的 training step 都使用过小的 learning rate。

#### Round 1

<details><summary><em>[点击展开]</em></summary>

<br>

-   短时间、未充分训练的实验中表现良好的 hyperparameter，在训练时长大幅增加后未必仍然合适。不过，对某些类型的 hyperparameter，长短实验的结果往往有足够的相关性，使第 1 轮仍然有价值。
-   在较短的 training run 中找到的哪些 hyperparameter 值有望迁移到较长的 training run？这些问题都还需要进一步研究。根据目前掌握的情况，作者的推测按迁移可能性从高到低排列如下：
    -   很可能迁移
        -   训练早期的 instability（不稳定性）可以在第 1 轮用较少的 training step 解决。就迁移而言，这类 hyperparameter 可能是目前最有把握的。
            -   warmup（逐步升高 learning rate 的预热阶段）时长
            -   初始化
    -   较可能迁移
        -   model architecture 出现显著优势时，优势通常能够迁移，但很可能也有许多反例。
    -   可能迁移
        -   优化算法或 optimizer hyperparameter。我们认为它们可以“大致”迁移，可能性明显低于以上几项。
        -   data augmentation
        -   regularization
            -   如果无法完美拟合 training set，模型可能处于 regularization 收益很小的情形。
    -   不太可能迁移
        -   learning rate schedule 不太可能完整迁移。
            -   [这篇论文](https://arxiv.org/abs/2203.15556)认为连 decay schedule 都可以迁移，但我们认为这一结论并不普遍成立。例如，在少量 training step 下调优 sqrt decay（平方根衰减），再延长至大量 training step，会使训练的大部分阶段都在使用过小的更新步长。
                -   在训练预算极其充裕的情况下，大多数 schedule 可能都能达到“足够好”的效果，但调优后可能会看到明显的性能改善。
            -   [Understanding Short-Horizon Bias in Stochastic Meta-Optimization](https://arxiv.org/abs/1803.02021)阐述了只凭短期表现选择 learning rate 的风险。

</details>

#### Round 2

<details><summary><em>[点击展开]</em></summary>

<br>

-   使用第 1 轮中最好的 hyperparameter 配置运行训练。
-   **（推测）** 🤖 用额外的 step 延长以较高 learning rate 训练的阶段。
    -   例如，如果使用 linear schedule（线性日程），可以把 decay 阶段的长度保持为第 1 轮的值，并延长开头 learning rate 恒定的阶段。
    -   对于 cosine decay（余弦衰减），可以保留第 1 轮的基础 learning rate，并像 [Chinchilla 论文](https://arxiv.org/abs/2203.15556)那样增大 `max_train_steps`。
-   如果团队的建模和调优流程非常成熟，正式 training run 又耗时长、成本高，增加轮次可能有意义，不过很多情况下没有这个必要。
    -   前面已经介绍了如何从第 1 步 &rarr; 第 2 步迁移。如果不在意分析耗时，而高效利用算力是首要考虑，那么理想的做法是在多轮调优中按指数增加 training run 的时长，完成一个 study 的总耗时也会随之增加。
        -   在每一轮中，系统地验证之前的选择在这一轮是否仍然成立。
        -   从第 i 步到第 i+1 步，新的想法经过时长逐步增加的实验验证，逐渐降低采用这些想法的风险。

</details>

## Additional guidance for the training pipeline

### Optimizing the input pipeline

***概要：*** *input-bound pipeline（受数据输入限制的流水线）的成因和解决办法高度依赖具体任务。使用 profiler（性能分析工具）诊断，并留意常见问题。*

-   使用适当的 profiler 诊断 input-bound pipeline。例如，JAX 可以使用 [Perfetto](https://jax.readthedocs.io/en/latest/profiling.html)，TensorFlow 可以使用 [TensorFlow profiler](https://www.tensorflow.org/guide/profiler)。
-   具体成因和解决办法最终都高度依赖任务。出于整体工程考虑（例如尽量减少磁盘占用），有时值得接受一定的 input pipeline 性能损失。
-   常见成因如下：
    -   数据与训练进程不在同一位置，产生 I/O（输入和输出）延迟（例如通过网络读取训练数据时）。
    -   在线 data preprocessing（数据预处理）开销大（可以考虑离线 preprocessing一次并保存结果）。
    -   意外引入的同步屏障干扰 data pipeline 的 prefetch（预取）。例如，CommonLoopUtils 在设备和主机之间同步指标时可能发生这种情况（[链接](https://github.com/google/CommonLoopUtils/blob/fea2518ada8814a78e1492023fd9f00edb0b0568/clu/metrics.py#L291)）。
-   常用方法如下：
    -   在 input pipeline 中加入样本预取（例如 [tf.data.Dataset.prefetch](https://www.tensorflow.org/guide/data_performance#prefetching)）。
    -   尽可能在 pipeline 的早期移除各样本中未使用的特征和元数据。
    -   增加为 input pipeline 生成样本的作业副本数。例如，使用 [tf.data service](https://www.tensorflow.org/api_docs/python/tf/data/experimental/service)。

### Evaluating model performance

***概要：*** *评估时使用比训练时更大的 batch size。每隔固定的 training step 进行一次评估。不要按固定的时间间隔评估。*

#### Evaluation settings

<details><summary><em>[点击展开]</em></summary>

<br>

-   可以在多种场景下评估模型性能。
    -   **Online evaluation（在线评估）** 是在模型于生产环境中提供预测时收集指标。
    -   **Offline evaluation（离线评估）** 是在具有生产环境代表性的离线 training set、validation set（验证集）或 test set（测试集）上运行模型时收集指标。
    -   **Periodic evaluations（定期评估）** 是在模型训练期间收集指标。它们可以作为 offline evaluation 的近似，也可以在 offline evaluation 所用数据的子集上进行，或者两者兼有。
-   Online evaluation 是金标准，但在模型开发阶段通常不切实际。
-   视具体问题而定，offline evaluation 可能相当复杂，且计算开销较高。
-   Periodic evaluations 最实用也最经济，但可能无法完全反映生产环境。
    -   定期评估的目标是用快捷的方法近似 offline evaluation，同时保证训练期间获得的信号可靠。

</details>

#### Setting up periodic evaluations

<details><summary><em>[点击展开]</em></summary>

<br>

-   在训练期间定期开展评估，可以实时监控训练进展，[便于回溯选择模型 checkpoint](#saving-checkpoints-and-retrospectively-selecting-the-best-checkpoint)，也便于[在训练结束时检查 training curve](#examining-the-training-curves)。
-   最简单的配置是在同一个计算实例上完成训练和定期评估，定期在两者之间切换。
    -   此时，评估的 batch size 应*至少*与训练的 batch size 一样大，因为评估时无需保留模型的 activation（激活值），每个样本的计算资源需求更低。
-   定期评估应每隔固定的 training step 进行一次。不要按固定的时间间隔评估。
    -   按时间间隔评估会增加解读 training curve 的难度，尤其是训练作业可能被抢占或受到网络延迟等问题影响时。
-   如果 training set、validation set 和 test set 经过打乱划分，验证或测试指标的周期性变化可能表明实现有缺陷，例如测试数据与训练数据重叠，或者训练数据没有正确打乱。每隔固定的 training step 评估，更容易发现这些问题。
-   当评估集的样本数无法被 batch size 整除时，可能会出现不完整的 batch。应正确设置填充样本的权重，避免 loss function（损失函数）受其影响而产生偏差。通常可以把这些填充样本的权重设为零。
-   每次评估都要保存足够的信息，以便离线分析。理想情况下应保存部分单个样本的预测结果，因为这些结果可能对调试非常有价值。
    -   生成 [SavedModels](https://www.tensorflow.org/guide/saved_model) 等产物，便于在评估作业结束后按需检查模型。

</details>

#### Choosing a sample for periodic evaluation

<details><summary><em>[点击展开]</em></summary>

<br>

-   定期评估作业的速度可能不足以在合理的时间内计算整个离线评估集上的指标，因此经常需要对数据进行抽样。
-   构建抽样数据集时，我们会考虑以下因素：
    -   <ins>样本量</ins>
        -   检查定期评估作业使用的抽样数据集上的性能是否与完整离线评估集上的性能一致，确保抽样集与完整数据集之间没有偏差。
        -   定期评估所用数据集应足够小，便于对其全部样本生成模型预测，同时也要足够大，才能准确衡量模型的改善（例如，避免改善幅度被标签噪声淹没）。
        -   数据集应足够大，使我们在多个 trial 中依次进行这类评估时，仍能得到准确的估计。这样可以避免随着时间推移自适应地“拟合” validation set，却无法泛化到留出的 test set。不过，在实践中很少需要为此担心。
    -   <ins>类别不平衡的数据集</ins>
        -   对于类别不平衡的数据集，稀有类别样本的性能指标往往噪声较大。
        -   如果某个类别的样本数较少，可以记录预测正确的样本数量，从而更好地理解准确率的改善（sensitivity 提升 .05 听起来可观，但这是否只是因为多预测对了一个样本？）。

</details>

### Saving checkpoints and retrospectively selecting the best checkpoint

***概要：*** *训练固定步数，并在运行结束后回溯选择其中表现最好的 checkpoint。*

-   大多数 deep learning 框架支持 [model checkpointing（保存模型状态）](https://flax.readthedocs.io/en/latest/api_reference/flax.training.html)，即定期将模型当前的状态保存到磁盘。这样，训练作业能够应对计算实例中断。
-   表现最好的 checkpoint 往往出现在训练结束之前，尤其是 validation set 性能围绕某个值波动、没有继续提升时。
-   配置训练流程，使其在训练期间保留截至当前的前 N 个最佳 checkpoint。训练结束后，选择训练期间表现最好的 checkpoint 即可完成模型选择。我们称此方法为 **retrospective optimal checkpoint selection（回溯选择最优 checkpoint）**。
-   通常无需支持在训练中预先决定是否 early stopping（提前停止训练），因为我们已经提前指定了 trial 的预算，并且会保留截至当前的前 N 个最佳 checkpoint。

### Setting up experiment tracking

***概要：*** *跟踪不同实验时，要记下关键信息，例如 study 中最佳 checkpoint 的性能和对该 study 的简短说明。*

-   对于我们处理过的这类建模问题，用电子表格跟踪实验结果很有帮助。表格一般有以下几列：
    -   study 名称
    -   study 配置的存储位置链接。
    -   study 的备注或简短说明。
    -   已运行的 trial 数量
    -   study 中最优 checkpoint 在 validation set 上的性能。
    -   用于复现的具体命令，或关于启动训练所需的未提交改动的备注。
-   找一个至少能够记录上述信息，并且方便相关人员使用的跟踪系统。实验一旦缺乏记录，就形同从未做过。

### Batch normalization implementation details

***概要：*** *目前 batch norm 通常可用 LayerNorm 替代。如果仍需使用 batch norm，则在改变 batch size 或主机数量时，有些细节需要处理。*

-   Batch norm 使用当前 batch 中activation 的均值和方差对 activation做归一化。在多设备场景下，除非显式同步，否则各设备的这些统计量不同。
-   根据一些经验报告（主要基于 ImageNet），只用约 64 个样本计算这些归一化统计量，实际效果反而更好（见[这篇论文](https://arxiv.org/abs/1705.08741)中的 Ghost Batch Norm）。
-   将总 batch size 与用于计算 batch norm 统计量的样本数分开设置，对比较不同的 batch size 尤其有用。
-   Ghost Batch Norm 的实现有时无法正确处理每台设备的 batch size > virtual batch size（用于计算统计量的虚拟 batch 大小）的情况。此时需要在每台设备上对 batch 进行再抽样，以取得数量正确的样本来计算 batch norm 统计量。
-   测试模式下 batch norm 使用的 exponential moving average（指数移动平均，EMA）只是训练统计量的线性组合，因此只需在写入 checkpoint 之前同步。这些 EMA 在一些常见的 batch norm 实现中没有同步，实现只会保存首台设备的 EMA。

### Considerations for multi-host pipelines

***概要：*** *多主机训练很容易在日志记录、评估、RNG（随机数生成器）、checkpoint 保存和 data sharding（数据分片）中引入缺陷。*

-   确保训练流程只在一台主机上记录日志和保存 checkpoint。
-   确保在执行评估或保存 checkpoint 之前，所有主机已同步 batch norm 统计量。
-   模型初始化所用的 RNG seed（随机数种子）必须在各主机之间保持一致，数据打乱或 preprocessing所用的 seed 则必须因主机而异。应清楚标记这两类 seed。
-   通常建议将数据文件分片到不同主机，以提高性能。

## FAQs

### What is the best learning rate decay schedule family?

<details><summary><em>[点击展开]</em></summary>

<br>

-   这个问题仍有待研究。目前还不清楚如何设计一组严谨的实验，有把握地回答哪一种 learning rate decay schedule “最好”。
-   尽管目前还不知道哪一类 schedule 最好，我们确信采用某种非恒定 learning rate schedule，并对其进行调优很重要。
-   优化过程的不同阶段各有最合适的 learning rate。采用某种 schedule，可以提高模型在训练中遇到合适 learning rate 的概率。

</details>

### Which learning rate decay should I use as a default?

<details><summary><em>[点击展开]</em></summary>
<br>

-   我们倾向于使用 linear decay（线性衰减）或 cosine decay，其他许多类型的 schedule 可能也有不错的表现。

</details>

### Why do some papers have complicated learning rate schedules?

<details><summary><em>[点击展开]</em></summary>
<br>

-   论文采用复杂的分段 learning rate（LR）decay schedule 的情况并不少见。
-   读者常常想知道作者是如何得到如此复杂的 schedule 的。
-   很多复杂的 LR decay schedule 都是根据 validation set 性能临时调整出来的：
    1.  用某种简单的 LR decay（或恒定的 learning rate）启动一次 training run。
    2.  继续训练，直到性能看起来停滞。此时暂停训练，再从暂停处恢复，换用可能更陡的 LR decay schedule（或更小的恒定 learning rate）。重复这一过程，直到会议投稿或上线截止时间。
-   直接照搬最终得到的 *schedule* 通常并不妥当，因为具体哪个 schedule 最好会受许多其他 hyperparameter 的取值影响。
    -   更好的做法是复用生成该 schedule 的*算法*。如果 schedule 源于随意的人工判断，通常很难这样做。
-   如果能够完全自动化，使用这类依赖 validation error 的 schedule 是可行的。有人参与决策且依赖 validation error 的 schedule 容易失效，也难以复现，因此我们建议避免使用。
    -   如需发布使用这类 schedule 得到的结果，请尽量先使其完全可复现。

</details>

### How should Adam’s hyperparameters be tuned?

<details><summary><em>[点击展开]</em></summary>
<br>

-   如前所述，关于 search space 及其中应采样多少点，很难给出普遍适用的结论。Adam 的各个 hyperparameter 重要性各有不同。以下经验规则适用于一个 study 的不同 trial 数量预算。
    -   如果 study 中的 trial 数量 < 10，只调优（基础）learning rate。
    -   如果有 10–25 个 trial，调优 learning rate 和 $\beta_1$。
    -   如果有 25 个或更多 trial，调优 learning rate、$\beta_1$ 和 $\epsilon$。
    -   如果可以运行远多于 25 个 trial，再额外调优 $\beta_2$。

</details>

### Why use quasi-random search instead of more sophisticated black box optimization algorithms during the exploration phase of tuning?

<details><summary><em>[点击展开]</em></summary>

-   在迭代调优过程中，如果当前的目的是尽可能深入地理解调优问题（即我们所说的 exploration 阶段），我们更倾向于采用基于 [low-discrepancy sequences（低差异序列）](https://en.wikipedia.org/wiki/Low-discrepancy_sequence)的 quasi-random search，而非更复杂的 black box optimization（黑箱优化）工具。Bayesian optimization 和类似工具更适合 exploitation 阶段。
-   基于随机平移的 low-discrepancy sequence 的 quasi-random search，可以理解为“加入扰动并打乱顺序的 grid search”。它以均匀且随机的方式探索给定的 search space，搜索点比 random search 分布得更均匀。
-   相比更复杂的 black box optimization 工具（例如 Bayesian optimization、evolutionary algorithm（演化算法）），quasi-random search 有如下优势：
    1.  采用非自适应的方式对 search space 采样，事后分析时就可以改变调优目标，无需重新运行实验。
        -   例如，我们通常希望找到训练期间某一步达到最低 validation error 的 trial。quasi-random search 的非自适应性也让我们可以根据最终 validation error、training error 或其他评估指标选出最佳 trial，无需重新运行任何实验。
    2.  Quasi-random search 的行为一致，并且在统计意义上可复现。
        -   即使搜索算法的实现有变化，只要保持相同的均匀性特征，就应该能复现六个月前的 study。复杂的 Bayesian optimization 软件在版本间可能有重大实现变化，使旧搜索难以复现。有时也无法回退到旧实现（例如该优化工具以服务方式运行时）。
    3.  由于 quasi-random search 均匀探索 search space，我们更容易解读搜索结果，以及它们对 search space 有何启示。
        -   例如，如果 quasi-random search 遍历找到的最佳点位于 search space 的边界，就有较充分的理由考虑调整 search space 的边界，虽然也有例外。[这一节](#identifying-bad-search-space-boundaries)有更详细的说明。自适应的 black box optimization 算法可能因为前几个 trial 的结果不佳而忽略 search space 的中间区域，即使那里有表现同样好的点。好的优化算法正需要借助这种非均匀性来加快搜索。
    4.  采用 quasi-random search（或其他非自适应搜索算法）时，改变并行运行和顺序运行的 trial 数量，不会导致有统计意义的结果差异。采用自适应算法时，结果则可能存在这种差异。
    5.  更复杂的搜索算法未必总能正确处理不可行的点，特别是算法设计时没有考虑神经网络 hyperparameter tuning 的情况。
    6.  Quasi-random search 简单易用，尤其适合许多调优 trial 同时运行的情况。
        -   据实际案例中的经验[^3]，自适应算法很难胜过拥有两倍预算的 quasi-random search，特别是需要并行运行大量 trial 时，因为此时启动新 trial 时几乎没有机会利用先前 trial 的结果。
        -   如果缺少 Bayesian optimization 和其他高级 black box optimization 方法的专业知识，可能无法得到这些方法理论上能提供的收益。在真实的 deep learning 调优条件下对高级 black box optimization 算法做基准测试十分困难。这些算法是当前活跃的研究领域，越复杂的算法，对经验不足的使用者越容易有难以察觉的问题。熟练掌握这些方法的研究者能取得良好结果，但在高并行度条件下，search space 和预算通常重要得多。
-   如果计算资源只允许少量 trial 同时运行，并且能负担许多顺序运行的 trial，Bayesian optimization 的吸引力就会大很多，尽管它会使调优结果更难解读。

[^3]: Ben Recht 和 Kevin Jamieson [指出](http://www.argmin.net/2016/06/20/hypertuning/)，拥有两倍预算的 random search 是表现很强的 baseline（[Hyperband 论文](https://jmlr.org/papers/volume18/16-558/16-558.pdf)也提出了类似的论点）。在某些 search space 和问题上，最先进的 Bayesian optimization 技术当然也能大幅胜过拥有两倍预算的 random search。但根据我们的经验，在高并行度条件下，Bayesian optimization 没有机会查看先前 trial 的结果，因此更难胜过拥有两倍预算的 random search。

</details>

### Where can I find an implementation of quasi-random search?

<details><summary><em>[点击展开]</em></summary>
<br>

-   [Open-Source Vizier](https://github.com/google/vizier)提供了 [quasi-random search 的实现](https://github.com/google/vizier/blob/main/vizier/_src/algorithms/designers/quasi_random.py)。在[这个使用示例](https://oss-vizier.readthedocs.io/en/latest/guides/user/running_vizier.html)中设置 `algorithm="QUASI_RANDOM_SEARCH"` 即可使用。
-   [这里](https://github.com/mlcommons/algorithmic-efficiency/blob/main/algorithmic_efficiency/halton.py)还有另一个实现。
-   上述两个实现都为给定的 search space 生成 Halton sequence（用于均匀覆盖空间的低差异序列），目标是实现 https://arxiv.org/abs/1706.03200 所建议的经过平移和扰乱的 Halton sequence。
-   如果没有基于 low-discrepancy sequence 的 quasi-random search 算法，可以用 pseudo random uniform search（伪随机均匀搜索）代替，不过效率可能略低。
    -   在 1–2 维的 search space 中，也可以使用 grid search，但更高维度中不宜采用（见 [Bergstra & Bengio, 2012](https://www.jmlr.org/papers/v13/bergstra12a.html)）。

</details>

### How many trials are needed to get good results with quasi-random search?

<details><summary><em>[点击展开]</em></summary>
<br>

<p align="center">
<img src="https://raw.githubusercontent.com/google-research/tuning_playbook/main/assets/have_we_sampled_enough.png" width="49%" alt="A box plot showing the importance of sampling enough">
</p>

<p align="center"><b>图 3：</b> 在 ImageNet 上用 100 个 trial 对一个 ResNet-50 进行调优。通过 bootstrapping（有放回地重采样）模拟不同大小的调优预算。上方的箱线图显示了各个 trial 预算下的最佳性能。

-   这个问题没有普遍适用的答案，但可以考察具体例子。
-   如图 3 所示，一个 study 中的 trial 数量可以显著影响结果。
    -   请留意采样 6 个 trial 和采样 20 个 trial 时的四分位距差别有多大。
    -   即使有 20 个 trial，运气特别好和特别差的 study 之间的差异，很可能仍大于固定 hyperparameter、用不同的随机种子重新训练同一模型时的典型波动。对于这个工作负载，validation error rate 为 \~23% 时，典型波动可能约为 +/- 0.1%。

</details>

### How can optimization failures be debugged and mitigated?

<details><summary><em>[点击展开]</em></summary>
<br>


***概要：*** *如果模型在优化中遇到困难，应先解决这些困难，再尝试其他调整。诊断并修正训练失败仍是一个活跃的研究领域。*

<p align="center">
<img src="https://raw.githubusercontent.com/google-research/tuning_playbook/main/assets/stride_instability.png" width="80%" alt="Changing the strides in a single residual block in a WideResnet results in training instability.">
</p>


<p align="center"><b>图 4：</b> 将一个 WideResnet 中某个 residual block（残差块）的 stride（步幅）从 2x2 改为 1x1 会导致 training instability。较低的 learning rate 下性能没有下降，但在较高的 learning rate 下，训练会因不稳定而表现不佳。加入 1000 步 learning rate warmup 可以解决此例中的不稳定，使最大 learning rate 达到 .1 时仍能稳定训练。</p>

#### Identifying unstable workloads

-   learning rate 足够大时，任何工作负载都会变得不稳定。当训练不稳定迫使我们使用过小的 learning rate 时，才需要处理。
-   至少有两类 training instability 值得区分：
    1.  初始化时或训练早期的不稳定。
    2.  训练中途突然发生的不稳定。
-   可以系统地检查工作负载的稳定性问题。
    1.  做一次 learning rate sweep，找出最优 learning rate lr*。
    2.  将略高于 lr* 的各个 learning rate 对应的 training loss 曲线画出来。
    3.  如果在 learning rate > lr* 时发现 loss 不稳定（在训练的某些阶段上升），修正不稳定性很可能改善训练。
-   训练时记录完整 loss gradient（损失梯度）的 L2 norm（L2 范数）。异常值可能导致训练中途出现偶发的不稳定。这些记录可以帮助选择 gradient clipping（梯度裁剪）或 update clipping（更新量裁剪）的设置。

**注意：** 有些模型在训练最初期出现不稳定，恢复后则能缓慢而稳定地训练。**常见的评估频率可能不够高，因而漏掉这些问题！**

要检查这类问题，可以用 `lr = 2 * current best` 短训 \~500 步，并在每一步都做评估。

<p align="center">
<img src="https://raw.githubusercontent.com/google-research/tuning_playbook/main/assets/more_frequent_evals.png" width="80%" alt="Illustration of the value of more frequent evaluations at the start of
training.">
</p>

<p align="center"><b>图 5：</b> 说明训练刚开始时提高评估频率的价值。怀疑模型在训练早期不稳定时，可以采用这种方式。</p>

#### Potential fixes for common instability patterns

-   使用 learning rate warmup
    -   最适合处理训练早期的不稳定。
-   使用 gradient clipping
    -   对训练早期和中途的不稳定都有效，也可能修正某些仅靠 warmup 无法处理的初始化问题。
-   尝试新的 optimizer
    -   Adam 有时能处理 Momentum 无法解决的不稳定性。这是一个活跃的研究领域。
-   确认 model architecture 采用了合适的惯用做法和初始化方式（见下文示例）。
    -   如果模型尚未包含 residual connection（残差连接）和 normalization（归一化），可以添加它们。
-   将 normalization 放在残差分支内部。例如 x + f(Norm(x))。
-   已知 Norm(x + f(x)) 会引发问题。
-   尝试将残差分支初始化为 0（例如 [ReZero init](https://arxiv.org/abs/2003.04887)）。
-   降低 learning rate
    -   这是最后的手段。

#### Learning rate warmup

<p align="center">
<img src="https://raw.githubusercontent.com/google-research/tuning_playbook/main/assets/instability_during_warmup.png" width="80%" alt="An example of instability during a warmup period (note the horizontal axis log
scale).">
</p>

<p align="center"><b>图 6：</b> warmup 阶段出现不稳定的示例（注意横轴采用对数刻度）。本例需要 40k 步 warmup 才能成功训练。</p>

##### When to apply learning rate warmup

<p align="center">
<img src="https://raw.githubusercontent.com/google-research/tuning_playbook/main/assets/axis_model_with_instability.png" width="49%" alt="Axis plot for model with instability">
</p>

<p align="center"><b>图 7a：</b> 一个训练不稳定的模型对应的 hyperparameter axis plot（沿某个 hyperparameter 绘制结果的图）示例。最优 learning rate 正好在可行范围的边界。出现 NaN（非数值）或异常高 loss 的 trial 被定义为“不可行”。</p>

<p align="center">
<img src="https://raw.githubusercontent.com/google-research/tuning_playbook/main/assets/loss_model_with_instability.png" width="49%" alt="Loss curve for model with instability">
</p>

<p align="center"><b>图 7b：</b> 以出现不稳定的 learning rate 训练得到的 training loss。</p>

-   图 7a 的 hyperparameter axis plot 显示模型可能存在优化不稳定，因为最优 learning rate 正好处在出现不稳定的临界点。
-   图 7b 展示了如何进一步核查这一点，即查看用这个峰值的 5 倍或 10 倍 learning rate 训练模型时的 training loss。如果图中 loss 稳定下降后突然上升（例如上图第 \~10k 步），模型很可能存在优化不稳定。

##### How to apply learning rate warmup

<p align="center">
<img src="https://raw.githubusercontent.com/google-research/tuning_playbook/main/assets/beneficial_effect_warmup.png" width="80%" alt="Beneficial effect of warmup on training instabilities">
</p>

<p align="center"><b>图 8：</b> learning rate warmup 对处理训练不稳定问题的帮助。</p>

-   根据上一节的说明，这里假设操作者已经找出了模型开始变得不稳定时的 learning rate。这个值就是 `unstable_base_learning_rate`。
-   warmup 是在现有 schedule 前加一段 learning rate schedule，将 learning rate 从 0 逐渐提高到某个能稳定训练的 `base_learning_rate`。这个值至少比 `unstable_base_learning_rate` 高一个数量级。默认可尝试将 `base_learning_rate` 设为 `unstable_base_learning_rate` 的 10 倍。也可以用 `unstable_base_learning_rate` 的约 100 倍再执行一遍整个流程。具体 schedule 如下：
    -   在 `warmup_steps` 步内从 0 逐渐提高到 `base_learning_rate`。
    -   以恒定的 learning rate 训练 `post_warmup_steps` 步。
-   我们的目标是找到最短的 `warmup_steps`，使训练能够使用远高于 `unstable_base_learning_rate` 的峰值 learning rate。
-   因此，对每个 `base_learning_rate`，都需要调优 `warmup_steps` 和 `post_warmup_steps`。通常可以把 `post_warmup_steps` 设为 `2*warmup_steps`。
-   warmup 可以独立于现有 decay schedule 调优。应对 `warmup_steps` 做跨多个数量级的 sweep。例如，一个 study 可以尝试 [10, 10<sup>3</sup>, 10<sup>4</sup>, 10<sup>5</sup>]。可行的最大候选值不应超过 `max_train_steps` 的 10%。
-   找到一个在 `base_learning_rate` 下不会使训练发散的 `warmup_steps` 后，就应将它应用于 baseline model（用作比较基准的模型）。具体来说，把这段 schedule 加在现有 schedule 之前，再使用上面介绍的最优 checkpoint 选择方法，将这次实验与 baseline 比较。例如，原来的 `max_train_steps` 是 10,000，再用 `warmup_steps` 设置 1000 步 warmup，则新流程总共应训练 11,000 步。
-   如果稳定训练需要很长的 `warmup_steps`（>5% 的 `max_train_steps`），可能需要相应增大 `max_train_steps`。
-   对所有工作负载而言，并没有统一的“典型”值。有些模型只需要 100 步，其他模型（特别是 Transformer）可能需要 40k 步以上。

#### Gradient clipping

<p align="center">
<img src="https://raw.githubusercontent.com/google-research/tuning_playbook/main/assets/gradient_clipping.png" width="80%" alt="Gradient clipping on early training instabilities">
</p>

<p align="center"><b>图 9：</b> gradient clipping 修正训练早期不稳定的示意图。</p>

-   梯度过大或出现梯度异常值时，gradient clipping 最有用。
-   裁剪可以修正训练早期的不稳定（早期 gradient norm 很大），也可以修正训练中途的不稳定（中途梯度突然飙升）。
-   有时延长 warmup 能解决裁剪无法处理的不稳定问题，见[上文这一节](#How-to-apply-learning-rate-warmup)。
    -   🤖 在 warmup 期间进行裁剪会怎样？
-   理想的裁剪阈值略高于“典型”的 gradient norm（梯度范数）。
-   下面是 gradient clipping 的一种做法：
    -   如果 gradient norm $\left | g \right |$ 大于 gradient clipping 阈值 $\lambda$，则令 ${g}'= \lambda \times \frac{g}{\left | g \right |}$，其中 ${g}'$ 是新的梯度。
-   训练时记录裁剪前的 gradient norm。默认生成：
    -   gradient norm 随 step 变化的曲线图
    -   所有 step 的 gradient norm 汇总直方图
-   根据 gradient norm 的第 90 百分位数选取 gradient clipping 阈值。
    -   阈值取决于工作负载，第 90 百分位是一个合适的起点。如果效果不佳，可以调优这个阈值。
    -   🤖 能否采用某种自适应策略？
-   如果尝试 gradient clipping 后仍存在不稳定问题，可以增大裁剪力度，即减小阈值。
-   极为激进的 gradient clipping 实质上是以一种不寻常的方式降低 learning rate。如果发现裁剪力度已经极为激进，直接降低 learning rate 可能更合适。
-   如果有 >50% 的更新以某种方式被裁剪，通常就可视为“极为激进”。
-   如果必须用极为激进的 gradient clipping 处理训练不稳定，直接降低 learning rate 也可以。

</details>

### Why do you call the learning rate and other optimization parameters hyperparameters? They are not parameters of any prior distribution.

<details><summary><em>[点击展开]</em></summary>
<br>

-   “hyperparameter”在 Bayesian machine learning（贝叶斯机器学习）中确实有精确的[含义](https://en.wikipedia.org/wiki/Hyperparameter)。将 deep learning 中调优的 learning rate 及大多数其他参数称作“hyperparameter”，并不符合严格的术语用法。
-   我们更愿意用“metaparameter”（元参数）指 deep learning 中要调优的 learning rate、架构参数及其他量，因为这样可以避免误用“hyperparameter”一词带来的混淆。在讨论 Bayesian optimization 时尤其容易混淆，因为 probabilistic response surface model（用于描述响应曲面的概率模型）也有自己的、符合严格定义的 hyperparameter。
-   尽管可能引起混淆，hyperparameter 一词在 deep learning 社区已十分普及。
-   本文面向广泛的读者，其中有许多人可能并不了解这一术语细节。我们选择沿用这个术语，接受它在该领域引入的一种混淆，希望避免另一种混淆。
-   如果发表研究论文，我们可能会做出不同的选择。我们也鼓励其他人在大多数情况下改用“metaparameter”。

</details>

### Why shouldn't the batch size be tuned to directly improve validation set performance?

<details><summary><em>[点击展开]</em></summary>
<br>

-   改变 batch size，同时*保持 training pipeline 的其他细节不变*，通常会影响 validation set 上的性能。
-   不过，如果分别针对每种 batch size 优化 training pipeline，两种 batch size 在 validation set 上的性能差异通常就会消失。
-   optimizer hyperparameter（例如 learning rate、momentum）和 regularization hyperparameter 与 batch size 的相互作用最强，因此最有必要对每种 batch size 分别调优这些 hyperparameter。
    - 较小的 batch size 会因样本方差而给训练算法引入更多噪声，这些噪声可以产生 regularization 效果。因此，较大的 batch size 可能更容易产生 overfitting，也可能需要更强的 regularization、额外的 regularization 方法，或两者兼顾。
- 此外，改变 batch size 时[可能需要调整 training step 数量](#choosing-the-batch-size-to-minimize-training-time)。
-   考虑这些影响后，目前没有令人信服的证据表明 batch size 会影响 validation set 上可以达到的最高性能（见 [Shallue et al. 2018](https://arxiv.org/abs/1811.03600)）。

</details>

### What are the update rules for all the popular optimization algorithms?

<details><summary><em>[点击展开]</em></summary>

<br>

#### Stochastic gradient descent (SGD)

$$\theta_{t+1} = \theta_{t} - \eta_t \nabla \mathcal{l}(\theta_t)$$

#### Momentum

$$v_0 = 0$$

$$v_{t+1} = \gamma v_{t} + \nabla \mathcal{l}(\theta_t)$$

$$\theta_{t+1} = \theta_{t} - \eta_t v_{t+1}$$

#### Nesterov

$$v_0 = 0$$

$$v_{t+1} = \gamma v_{t} + \nabla \mathcal{l}(\theta_t)$$

$$\theta_{t+1} = \theta_{t} - \eta_t( \gamma v_{t+1} + \nabla \mathcal{l}(\theta_{t}))$$

#### RMSProp

$$v_0 = 1 \text{,} m_0 = 0$$

$$v_{t+1} = \rho v_{t} + (1 - \rho) \nabla \mathcal{l}(\theta_t)^2$$

$$m_{t+1} = \gamma m_{t} + \frac{\eta_t}{\sqrt{v_{t+1} + \epsilon}}\nabla \mathcal{l}(\theta_t)$$

$$\theta_{t+1} = \theta_{t} - m_{t+1}$$

#### ADAM

$$m_0 = 0 \text{,} v_0 = 0$$

$$m_{t+1} = \beta_1 m_{t} + (1 - \beta_1) \nabla \mathcal{l} (\theta_t)$$

$$v_{t+1} = \beta_2 v_{t} + (1 - \beta_2) \nabla \mathcal{l}(\theta_t)^2$$

$$b_{t+1} = \frac{\sqrt{1 - \beta_2^{t+1}}}{1 - \beta_1^{t+1}}$$

$$\theta_{t+1} = \theta_{t} - \alpha_t \frac{m_{t+1}}{\sqrt{v_{t+1}} + \epsilon} b_{t+1}$$

#### NADAM

$$m_0 = 0 \text{,} v_0 = 0$$

$$m_{t+1} = \beta_1 m_{t} + (1 - \beta_1) \nabla \mathcal{l} (\theta_t)$$

$$v_{t+1} = \beta_2 v_{t} + (1 - \beta_2) \nabla \mathcal{l} (\theta_t)^2$$

$$b_{t+1} = \frac{\sqrt{1 - \beta_2^{t+1}}}{1 - \beta_1^{t+1}}$$

$$\theta_{t+1} = \theta_{t} - \alpha_t \frac{\beta_1 m_{t+1} + (1 - \beta_1) \nabla \mathcal{l} (\theta_t)}{\sqrt{v_{t+1}} + \epsilon} b_{t+1}$$

</details>

## Acknowledgments

-   感谢 Max Bileschi、Roy Frostig、Zelda Mariet、Stan Bileschi、Mohammad Norouzi、Chris DuBois 和 Charles Sutton 阅读手稿并提供宝贵反馈。
-   部分图表复用了 Naman Agarwal 最初为其他合作研究生成的实验数据。
-   感谢 Will Chen 对本文的呈现方式提出宝贵建议。
-   同时感谢 Rohan Anil 参与有益的讨论。

## Citing

```
@misc{tuningplaybookgithub,
  author = {Varun Godbole and George E. Dahl and Justin Gilmer and Christopher J. Shallue and Zachary Nado},
  title = {Deep Learning Tuning Playbook},
  url = {http://github.com/google-research/tuning_playbook},
  year = {2023},
  note = {Version 1.0}
}
```

## Contributing

-   Google 未对本项目提供官方产品支持。

-   欢迎向我们提供反馈！

    -   如果喜欢这份指南，请[给仓库加星](https://docs.github.com/en/get-started/exploring-projects-on-github/saving-repositories-with-stars#starring-a-repository)，或发邮件至 deep-learning-tuning-playbook \[at\] googlegroups.com。分享使用体验，有助于我们争取资源来继续制作这类资料。
    -   如果发现疑似错误，请提交 issue（GitHub 上的问题记录）发起讨论。如果有疑问或其他信息，且不适合提交 issue，请在 GitHub 上新建讨论主题。

-   正如前言所述，本文会持续更新。我们预计会定期做出大小不一的改进。如果希望收到通知，请 watch（订阅）此仓库（见[操作说明](https://docs.github.com/en/account-and-profile/managing-subscriptions-and-notifications-on-github/setting-up-notifications/configuring-notifications#configuring-your-watch-settings-for-an-individual-repository)）。

-   请先通过 issue 跟踪系统与作者沟通，再提交 pull request（GitHub 上的合并请求）。

### Contributor License Agreement

向本项目贡献内容时，必须签署 Contributor License Agreement（CLA，贡献者许可协议）。你或你的雇主保留对所贡献内容的版权。该协议允许我们将你贡献的内容作为项目的一部分使用和再分发。访问 <https://cla.developers.google.com/>，可以查看已有的协议记录或签署新协议。

通常只需提交一次 CLA。如果以前提交过，即使当时是为其他项目提交的，一般也无需再次提交。

### Code Reviews

所有提交都需要 review（代码审查），包括项目成员的提交。我们使用 GitHub pull request 进行 review。有关如何使用 pull request 的更多信息，请参阅 [GitHub 帮助](https://help.github.com/articles/about-pull-requests/)。

### Community Guidelines

本项目遵循 [Google 开源社区准则](https://opensource.google/conduct/)。
