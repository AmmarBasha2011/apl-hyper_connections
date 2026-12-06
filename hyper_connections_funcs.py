"""مولّد تلقائياً — مكتبة hyper_connections لـ APL.

مكتبة hyper_connections للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية hyper_connections، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

HYPER_CONNECTIONS_FUNCS = {
    "هيبير_كونيكتيونس_تريتون_سينخورن_تريتون_سينخورن": "hyper_connections.triton_sinkhorn.triton_sinkhorn",
    "هيبير_كونيكتيونس_تريتون_سينخورن_تريتون_سينخورن_فونكتيون": "hyper_connections.triton_sinkhorn.TritonSinkhornFunction",
    "هيبير_كونيكتيونس_تريتون_سينخورن_تريتون_سينخورن_فونكتيون_باكوارد": "hyper_connections.triton_sinkhorn.TritonSinkhornFunction.backward",
    "هيبير_كونيكتيونس_تريتون_سينخورن_تريتون_سينخورن_فونكتيون_فوروارد": "hyper_connections.triton_sinkhorn.TritonSinkhornFunction.forward",
    "هيبير_كونيكتيونس_تريتون_سينخورن_هل_تريتون_افيلابل": "hyper_connections.triton_sinkhorn.is_triton_available",
    "هيبير_كونيكتيونس_ريسيدوالس_GRU_جاتيد_ريسيدوال": "hyper_connections.residuals.GRUGatedResidual",
    "هيبير_كونيكتيونس_ريسيدوالس_GRU_جاتيد_ريسيدوال_فوروارد": "hyper_connections.residuals.GRUGatedResidual.forward",
    "هيبير_كونيكتيونس_ريسيدوالس_MV_قسّم_ريسيدوال_حدّث": "hyper_connections.residuals.MVSplitResidualUpdate",
    "هيبير_كونيكتيونس_ريسيدوالس_MV_قسّم_ريسيدوال_حدّث_بريبار": "hyper_connections.residuals.MVSplitResidualUpdate.prepare",
    "هيبير_كونيكتيونس_ريسيدوالس_MV_قسّم_ريسيدوال_حدّث_فوروارد": "hyper_connections.residuals.MVSplitResidualUpdate.forward",
    "هيبير_كونيكتيونس_ريسيدوالس_جاتيد_ريسيدوال": "hyper_connections.residuals.GatedResidual",
    "هيبير_كونيكتيونس_ريسيدوالس_جاتيد_ريسيدوال_فوروارد": "hyper_connections.residuals.GatedResidual.forward",
    "هيبير_كونيكتيونس_ريسيدوالس_ورثوجونال_ريسيدوال_حدّث": "hyper_connections.residuals.OrthogonalResidualUpdate",
    "هيبير_كونيكتيونس_ريسيدوالس_ورثوجونال_ريسيدوال_حدّث_فوروارد": "hyper_connections.residuals.OrthogonalResidualUpdate.forward",
    "هيبير_كونيكتيونس_فيت_اتينتيون": "hyper_connections.vit.Attention",
    "هيبير_كونيكتيونس_فيت_اتينتيون_فوروارد": "hyper_connections.vit.Attention.forward",
    "هيبير_كونيكتيونس_فيت_ترانسفورمير": "hyper_connections.vit.Transformer",
    "هيبير_كونيكتيونس_فيت_ترانسفورمير_فوروارد": "hyper_connections.vit.Transformer.forward",
    "هيبير_كونيكتيونس_فيت_زوج": "hyper_connections.vit.pair",
    "هيبير_كونيكتيونس_فيت_في_T": "hyper_connections.vit.ViT",
    "هيبير_كونيكتيونس_فيت_في_T_فوروارد": "hyper_connections.vit.ViT.forward",
    "هيبير_كونيكتيونس_فيت_فيد_فوروارد": "hyper_connections.vit.FeedForward",
    "هيبير_كونيكتيونس_فيت_فيد_فوروارد_فوروارد": "hyper_connections.vit.FeedForward.forward",
    "هيبير_كونيكتيونس_م_H_كف_2_RMS_نورم": "hyper_connections.mHCv2.RMSNorm",
    "هيبير_كونيكتيونس_م_H_كف_2_RMS_نورم_فوروارد": "hyper_connections.mHCv2.RMSNorm.forward",
    "هيبير_كونيكتيونس_م_H_كف_2_أضف": "hyper_connections.mHCv2.add",
    "هيبير_كونيكتيونس_م_H_كف_2_اتينتيون_بول_ريدوك_تدفق": "hyper_connections.mHCv2.AttentionPoolReduceStream",
    "هيبير_كونيكتيونس_م_H_كف_2_اتينتيون_بول_ريدوك_تدفق_فوروارد": "hyper_connections.mHCv2.AttentionPoolReduceStream.forward",
    "هيبير_كونيكتيونس_م_H_كف_2_افتراضي": "hyper_connections.mHCv2.default",
    "هيبير_كونيكتيونس_م_H_كف_2_تدفق_يمبيد": "hyper_connections.mHCv2.StreamEmbed",
    "هيبير_كونيكتيونس_م_H_كف_2_تدفق_يمبيد_فوروارد": "hyper_connections.mHCv2.StreamEmbed.forward",
    "هيبير_كونيكتيونس_م_H_كف_2_جلب_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.mHCv2.get_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_م_H_كف_2_جلب_ينيت_اند_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.mHCv2.get_init_and_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_م_H_كف_2_ديفيسيبل_حسب": "hyper_connections.mHCv2.divisible_by",
    "هيبير_كونيكتيونس_م_H_كف_2_ريسيدوال": "hyper_connections.mHCv2.Residual",
    "هيبير_كونيكتيونس_م_H_كف_2_ريسيدوال_ديبث_كونيكتيون": "hyper_connections.mHCv2.Residual.depth_connection",
    "هيبير_كونيكتيونس_م_H_كف_2_ريسيدوال_ديكورات_برانتش": "hyper_connections.mHCv2.Residual.decorate_branch",
    "هيبير_كونيكتيونس_م_H_كف_2_ريسيدوال_فوروارد": "hyper_connections.mHCv2.Residual.forward",
    "هيبير_كونيكتيونس_م_H_كف_2_ريسيدوال_ويدث_كونيكتيون": "hyper_connections.mHCv2.Residual.width_connection",
    "هيبير_كونيكتيونس_م_H_كف_2_سجل_دومين_سينخورن_كنوبس": "hyper_connections.mHCv2.log_domain_sinkhorn_knopps",
    "هيبير_كونيكتيونس_م_H_كف_2_سينخورن_كنوبس": "hyper_connections.mHCv2.sinkhorn_knopps",
    "هيبير_كونيكتيونس_م_H_كف_2_ل_1_نورم": "hyper_connections.mHCv2.l1norm",
    "هيبير_كونيكتيونس_م_H_كف_2_مانيفولد_كونسترينيد_هيبير_كونيكتيونس": "hyper_connections.mHCv2.ManifoldConstrainedHyperConnections",
    "هيبير_كونيكتيونس_م_H_كف_2_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_جلب_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.mHCv2.ManifoldConstrainedHyperConnections.get_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_م_H_كف_2_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_جلب_ينيت_اند_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.mHCv2.ManifoldConstrainedHyperConnections.get_init_and_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_م_H_كف_2_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_ديبث_كونيكتيون": "hyper_connections.mHCv2.ManifoldConstrainedHyperConnections.depth_connection",
    "هيبير_كونيكتيونس_م_H_كف_2_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_ديكورات_برانتش": "hyper_connections.mHCv2.ManifoldConstrainedHyperConnections.decorate_branch",
    "هيبير_كونيكتيونس_م_H_كف_2_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_فوروارد": "hyper_connections.mHCv2.ManifoldConstrainedHyperConnections.forward",
    "هيبير_كونيكتيونس_م_H_كف_2_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_ويدث_كونيكتيون": "hyper_connections.mHCv2.ManifoldConstrainedHyperConnections.width_connection",
    "هيبير_كونيكتيونس_م_H_كف_2_يدينتيتي": "hyper_connections.mHCv2.identity",
    "هيبير_كونيكتيونس_م_H_كف_2_يكسيستس": "hyper_connections.mHCv2.exists",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_RMS_نورم": "hyper_connections.manifold_constrained_hyper_connections.RMSNorm",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_RMS_نورم_فوروارد": "hyper_connections.manifold_constrained_hyper_connections.RMSNorm.forward",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_أضف": "hyper_connections.manifold_constrained_hyper_connections.add",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_اتينتيون_بول_ريدوك_تدفق": "hyper_connections.manifold_constrained_hyper_connections.AttentionPoolReduceStream",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_اتينتيون_بول_ريدوك_تدفق_فوروارد": "hyper_connections.manifold_constrained_hyper_connections.AttentionPoolReduceStream.forward",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_افتراضي": "hyper_connections.manifold_constrained_hyper_connections.default",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_تدفق_يمبيد": "hyper_connections.manifold_constrained_hyper_connections.StreamEmbed",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_تدفق_يمبيد_فوروارد": "hyper_connections.manifold_constrained_hyper_connections.StreamEmbed.forward",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_جلب_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.manifold_constrained_hyper_connections.get_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_جلب_ينيت_اند_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.manifold_constrained_hyper_connections.get_init_and_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_ديفيسيبل_حسب": "hyper_connections.manifold_constrained_hyper_connections.divisible_by",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_ريسيدوال": "hyper_connections.manifold_constrained_hyper_connections.Residual",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_ريسيدوال_ديبث_كونيكتيون": "hyper_connections.manifold_constrained_hyper_connections.Residual.depth_connection",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_ريسيدوال_ديكورات_برانتش": "hyper_connections.manifold_constrained_hyper_connections.Residual.decorate_branch",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_ريسيدوال_فوروارد": "hyper_connections.manifold_constrained_hyper_connections.Residual.forward",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_ريسيدوال_ويدث_كونيكتيون": "hyper_connections.manifold_constrained_hyper_connections.Residual.width_connection",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_سجل_دومين_سينخورن_كنوبس": "hyper_connections.manifold_constrained_hyper_connections.log_domain_sinkhorn_knopps",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_سينخورن_كنوبس": "hyper_connections.manifold_constrained_hyper_connections.sinkhorn_knopps",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_ل_1_نورم": "hyper_connections.manifold_constrained_hyper_connections.l1norm",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس": "hyper_connections.manifold_constrained_hyper_connections.ManifoldConstrainedHyperConnections",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_جلب_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.manifold_constrained_hyper_connections.ManifoldConstrainedHyperConnections.get_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_جلب_ينيت_اند_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.manifold_constrained_hyper_connections.ManifoldConstrainedHyperConnections.get_init_and_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_ديبث_كونيكتيون": "hyper_connections.manifold_constrained_hyper_connections.ManifoldConstrainedHyperConnections.depth_connection",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_ديكورات_برانتش": "hyper_connections.manifold_constrained_hyper_connections.ManifoldConstrainedHyperConnections.decorate_branch",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_فوروارد": "hyper_connections.manifold_constrained_hyper_connections.ManifoldConstrainedHyperConnections.forward",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_ويدث_كونيكتيون": "hyper_connections.manifold_constrained_hyper_connections.ManifoldConstrainedHyperConnections.width_connection",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_يدينتيتي": "hyper_connections.manifold_constrained_hyper_connections.identity",
    "هيبير_كونيكتيونس_مانيفولد_كونسترينيد_هيبير_كونيكتيونس_يكسيستس": "hyper_connections.manifold_constrained_hyper_connections.exists",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_RMS_نورم": "hyper_connections.hyper_connections.RMSNorm",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_RMS_نورم_فوروارد": "hyper_connections.hyper_connections.RMSNorm.forward",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_أضف": "hyper_connections.hyper_connections.add",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_اتينتيون_بول_ريدوك_تدفق": "hyper_connections.hyper_connections.AttentionPoolReduceStream",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_اتينتيون_بول_ريدوك_تدفق_فوروارد": "hyper_connections.hyper_connections.AttentionPoolReduceStream.forward",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_افتراضي": "hyper_connections.hyper_connections.default",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_تدفق_يمبيد": "hyper_connections.hyper_connections.StreamEmbed",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_تدفق_يمبيد_فوروارد": "hyper_connections.hyper_connections.StreamEmbed.forward",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_تشانيل_أول_RMS_نورم": "hyper_connections.hyper_connections_channel_first.RMSNorm",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_تشانيل_أول_RMS_نورم_فوروارد": "hyper_connections.hyper_connections_channel_first.RMSNorm.forward",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_تشانيل_أول_افتراضي": "hyper_connections.hyper_connections_channel_first.default",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_تشانيل_أول_جلب_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.hyper_connections_channel_first.get_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_تشانيل_أول_جلب_ينيت_اند_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.hyper_connections_channel_first.get_init_and_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_تشانيل_أول_هيبير_كونيكتيونس": "hyper_connections.hyper_connections_channel_first.HyperConnections",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_تشانيل_أول_هيبير_كونيكتيونس_جلب_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.hyper_connections_channel_first.HyperConnections.get_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_تشانيل_أول_هيبير_كونيكتيونس_جلب_ينيت_اند_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.hyper_connections_channel_first.HyperConnections.get_init_and_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_تشانيل_أول_هيبير_كونيكتيونس_ديبث_كونيكتيون": "hyper_connections.hyper_connections_channel_first.HyperConnections.depth_connection",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_تشانيل_أول_هيبير_كونيكتيونس_ديكورات_برانتش": "hyper_connections.hyper_connections_channel_first.HyperConnections.decorate_branch",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_تشانيل_أول_هيبير_كونيكتيونس_فوروارد": "hyper_connections.hyper_connections_channel_first.HyperConnections.forward",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_تشانيل_أول_هيبير_كونيكتيونس_ويدث_كونيكتيون": "hyper_connections.hyper_connections_channel_first.HyperConnections.width_connection",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_تشانيل_أول_يدينتيتي": "hyper_connections.hyper_connections_channel_first.identity",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_تشانيل_أول_يكسيستس": "hyper_connections.hyper_connections_channel_first.exists",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_جلب_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.hyper_connections.get_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_جلب_ينيت_اند_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.hyper_connections.get_init_and_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ديفيسيبل_حسب": "hyper_connections.hyper_connections.divisible_by",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ريسيدوال": "hyper_connections.hyper_connections.Residual",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ريسيدوال_ديبث_كونيكتيون": "hyper_connections.hyper_connections.Residual.depth_connection",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ريسيدوال_ديكورات_برانتش": "hyper_connections.hyper_connections.Residual.decorate_branch",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ريسيدوال_فوروارد": "hyper_connections.hyper_connections.Residual.forward",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ريسيدوال_ويدث_كونيكتيون": "hyper_connections.hyper_connections.Residual.width_connection",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_هيبير_كونيكتيونس": "hyper_connections.hyper_connections.HyperConnections",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_هيبير_كونيكتيونس_جلب_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.hyper_connections.HyperConnections.get_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_هيبير_كونيكتيونس_جلب_ينيت_اند_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.hyper_connections.HyperConnections.get_init_and_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_هيبير_كونيكتيونس_ديبث_كونيكتيون": "hyper_connections.hyper_connections.HyperConnections.depth_connection",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_هيبير_كونيكتيونس_ديكورات_برانتش": "hyper_connections.hyper_connections.HyperConnections.decorate_branch",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_هيبير_كونيكتيونس_فوروارد": "hyper_connections.hyper_connections.HyperConnections.forward",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويدث_كونيكتيون": "hyper_connections.hyper_connections.HyperConnections.width_connection",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_برانتش_ينبوتس_افتراضي": "hyper_connections.hyper_connections_with_multi_branch_inputs.default",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_برانتش_ينبوتس_جلب_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.hyper_connections_with_multi_branch_inputs.get_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_برانتش_ينبوتس_جلب_ينيت_اند_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.hyper_connections_with_multi_branch_inputs.get_init_and_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_برانتش_ينبوتس_ديفيسيبل_حسب": "hyper_connections.hyper_connections_with_multi_branch_inputs.divisible_by",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_برانتش_ينبوتس_هيبير_كونيكتيونس": "hyper_connections.hyper_connections_with_multi_branch_inputs.HyperConnections",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_برانتش_ينبوتس_هيبير_كونيكتيونس_جلب_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.hyper_connections_with_multi_branch_inputs.HyperConnections.get_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_برانتش_ينبوتس_هيبير_كونيكتيونس_جلب_ينيت_اند_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.hyper_connections_with_multi_branch_inputs.HyperConnections.get_init_and_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_برانتش_ينبوتس_هيبير_كونيكتيونس_ديبث_كونيكتيون": "hyper_connections.hyper_connections_with_multi_branch_inputs.HyperConnections.depth_connection",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_برانتش_ينبوتس_هيبير_كونيكتيونس_ديكورات_برانتش": "hyper_connections.hyper_connections_with_multi_branch_inputs.HyperConnections.decorate_branch",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_برانتش_ينبوتس_هيبير_كونيكتيونس_فوروارد": "hyper_connections.hyper_connections_with_multi_branch_inputs.HyperConnections.forward",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_برانتش_ينبوتس_هيبير_كونيكتيونس_ويدث_كونيكتيون": "hyper_connections.hyper_connections_with_multi_branch_inputs.HyperConnections.width_connection",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_برانتش_ينبوتس_يدينتيتي": "hyper_connections.hyper_connections_with_multi_branch_inputs.identity",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_برانتش_ينبوتس_يكسيستس": "hyper_connections.hyper_connections_with_multi_branch_inputs.exists",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_RMS_نورم": "hyper_connections.hyper_connections_with_multi_input_streams.RMSNorm",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_RMS_نورم_فوروارد": "hyper_connections.hyper_connections_with_multi_input_streams.RMSNorm.forward",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_افتراضي": "hyper_connections.hyper_connections_with_multi_input_streams.default",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_بروج_اكت_سكال": "hyper_connections.hyper_connections_with_multi_input_streams.ProjActScale",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_بروج_اكت_سكال_فوروارد": "hyper_connections.hyper_connections_with_multi_input_streams.ProjActScale.forward",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_جلب_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.hyper_connections_with_multi_input_streams.get_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_جلب_ينيت_اند_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.hyper_connections_with_multi_input_streams.get_init_and_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_ريسيدوال": "hyper_connections.hyper_connections_with_multi_input_streams.Residual",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_ريسيدوال_ديبث_كونيكتيون": "hyper_connections.hyper_connections_with_multi_input_streams.Residual.depth_connection",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_ريسيدوال_ديكورات_برانتش": "hyper_connections.hyper_connections_with_multi_input_streams.Residual.decorate_branch",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_ريسيدوال_فوروارد": "hyper_connections.hyper_connections_with_multi_input_streams.Residual.forward",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_ريسيدوال_ويدث_كونيكتيون": "hyper_connections.hyper_connections_with_multi_input_streams.Residual.width_connection",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_هيبير_كونيكتيونس": "hyper_connections.hyper_connections_with_multi_input_streams.HyperConnections",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_هيبير_كونيكتيونس_جلب_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.hyper_connections_with_multi_input_streams.HyperConnections.get_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_هيبير_كونيكتيونس_جلب_ينيت_اند_يكسباند_ريدوك_تدفق_فونكتيونس": "hyper_connections.hyper_connections_with_multi_input_streams.HyperConnections.get_init_and_expand_reduce_stream_functions",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_هيبير_كونيكتيونس_ديبث_كونيكتيون": "hyper_connections.hyper_connections_with_multi_input_streams.HyperConnections.depth_connection",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_هيبير_كونيكتيونس_ديكورات_برانتش": "hyper_connections.hyper_connections_with_multi_input_streams.HyperConnections.decorate_branch",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_هيبير_كونيكتيونس_فوروارد": "hyper_connections.hyper_connections_with_multi_input_streams.HyperConnections.forward",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_هيبير_كونيكتيونس_ويدث_كونيكتيون": "hyper_connections.hyper_connections_with_multi_input_streams.HyperConnections.width_connection",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_ويث_مولتي_ينبوت_ستريمس_يكسيستس": "hyper_connections.hyper_connections_with_multi_input_streams.exists",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_يدينتيتي": "hyper_connections.hyper_connections.identity",
    "هيبير_كونيكتيونس_هيبير_كونيكتيونس_يكسيستس": "hyper_connections.hyper_connections.exists",
}

HYPER_CONNECTIONS_CONSTS = {
}

IMPORT_MODULES = ['hyper_connections', 'hyper_connections.hyper_connections', 'hyper_connections.hyper_connections_channel_first', 'hyper_connections.hyper_connections_with_multi_branch_inputs', 'hyper_connections.hyper_connections_with_multi_input_streams', 'hyper_connections.mHCv2', 'hyper_connections.manifold_constrained_hyper_connections', 'hyper_connections.residuals', 'hyper_connections.triton_sinkhorn', 'hyper_connections.vit']
IMPORT_CHECK = r"(?<![\w.])(?:hyper_connections)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

HYPER_CONNECTIONS_HELP = [
    "# hyper_connections - مكتبة hyper_connections للغة APL",
]

_HYPER_CONNECTIONS_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _hyper_connections_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in HYPER_CONNECTIONS_CONSTS:
        return HYPER_CONNECTIONS_CONSTS[word]
    if word in HYPER_CONNECTIONS_FUNCS:
        return HYPER_CONNECTIONS_FUNCS[word] + (open_paren or "")
    return match.group(0)


def HYPER_CONNECTIONS_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _HYPER_CONNECTIONS_TOKEN.sub(_hyper_connections_replace, text)
