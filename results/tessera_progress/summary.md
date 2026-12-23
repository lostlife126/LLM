# Tessera progress

Updated: 2026-12-24 04:46:21

Primary protocol: TinyShakespeare, vocab 1024, 2000 steps, batch 16, seq 64, dropout 0, eval_batches 8, Release AVX2, 4 threads; seeds 1234-1238.
Reference (Qwen/Gemma/Tessera) is frozen in `results/reference_5seeds/`.

## Progress by experiment

| experiment | preset | n | val loss (mean +/- std) | delta parent | delta base | delta qwen3 | delta gemma2 | ppl | acc % | top-5 % | MRR | BPB | ctx gain | sec | tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01_vnorm_off | tessera:v_norm=false | 5 | 4.3201 +/- 0.0066 | - | -0.0934 | +0.0000 | +0.5896 | 75.20 | 17.62 | 35.47 | 0.2685 | 2.6373 | 0.0736 | 140.3 | 14681 |
| 02_long_vnorm_off | tessera_long:v_norm=false | 5 | 4.2618 +/- 0.0074 | - | -0.1046 | -0.0583 | +0.5314 | 70.94 | 18.83 | 37.02 | 0.2813 | 2.6017 | 0.0760 | 188.4 | 10920 |
| 03_shared_vnorm_off | tessera_shared:v_norm=false | 5 | 4.2856 +/- 0.0105 | - | -0.0706 | -0.0345 | +0.5552 | 72.65 | 18.28 | 36.43 | 0.2762 | 2.6163 | 0.0701 | 177.1 | 11609 |
| 04_sandwich_norm | tessera:v_norm=false,sandwich_norm=true | 5 | 4.2699 +/- 0.0151 | -0.0501 | -0.1436 | -0.0501 | +0.5395 | 71.52 | 19.35 | 36.47 | 0.2830 | 2.6067 | 0.0791 | 131.2 | 15707 |
| 05_softcap | tessera:v_norm=false,attn_logit_softcapping=50,final_logit_softcapping=30 | 5 | 4.3234 +/- 0.0057 | +0.0033 | -0.0901 | +0.0033 | +0.5930 | 75.45 | 17.45 | 35.54 | 0.2673 | 2.6393 | 0.0759 | 138.3 | 14883 |
| 06_local_window | tessera:v_norm=false,sliding_window=32,sliding_window_pattern=2 | 5 | 4.3198 +/- 0.0032 | -0.0003 | -0.0937 | -0.0003 | +0.5894 | 75.17 | 17.73 | 35.64 | 0.2695 | 2.6371 | 0.0775 | 133.6 | 15574 |
| 07_tessera_6l | tessera:v_norm=false,n_layers=6 | 5 | 4.2773 +/- 0.0113 | -0.0428 | -0.1362 | -0.0428 | +0.5469 | 72.05 | 18.38 | 36.71 | 0.2776 | 2.6112 | 0.0780 | 181.0 | 11381 |
| 08_long_sandwich | tessera_long:v_norm=false,sandwich_norm=true | 5 | 4.1906 +/- 0.0141 | -0.0712 | -0.1757 | -0.1294 | +0.4602 | 66.07 | 21.23 | 38.53 | 0.3022 | 2.5583 | 0.0939 | 195.4 | 10641 |
| 09_shared_sandwich | tessera_shared:v_norm=false,sandwich_norm=true | 5 | 4.2576 +/- 0.0099 | -0.0280 | -0.0987 | -0.0625 | +0.5272 | 70.64 | 19.35 | 36.88 | 0.2849 | 2.5992 | 0.0715 | 204.0 | 10064 |
| 10_wide_sandwich | tessera:v_norm=false,d_model=128,ffn_hidden=352,sandwich_norm=true | 5 | 3.7230 +/- 0.0280 | -0.5469 | -0.6905 | -0.5970 | -0.0074 | 41.40 | 26.62 | 46.15 | 0.3649 | 2.2728 | 0.1274 | 351.7 | 5865 |
| 11_wide_long_sandwich | tessera_long:v_norm=false,d_model=128,ffn_hidden=352,sandwich_norm=true | 5 | 3.6288 +/- 0.0149 | -0.0943 | -0.7376 | -0.6913 | -0.1017 | 37.67 | 28.55 | 47.80 | 0.3826 | 2.2153 | 0.1481 | 455.8 | 4568 |
| 12_wide_long_hd64 | tessera_long:v_norm=false,d_model=128,ffn_hidden=352,sandwich_norm=true,head_dim_override=64 | 5 | 3.5911 +/- 0.0107 | -0.0376 | -0.7752 | -0.7289 | -0.1393 | 36.28 | 28.74 | 48.52 | 0.3860 | 2.1923 | 0.1676 | 656.1 | 3136 |
| 13_protocol_clip5_wide_hd64 | tessera_wide_hd64 | 5 | 3.5889 +/- 0.0023 | -0.0023 | - | -0.7312 | -0.1416 | 36.19 | 28.75 | 48.39 | 0.3863 | 2.1909 | 0.1609 | 504.8 | 4083 |
| 14_protocol_fullval_wide_hd64 | tessera_wide_hd64 | 5 | 3.6848 +/- 0.0041 | +0.0959 | - | -0.6353 | -0.0457 | 39.84 | 26.91 | 47.11 | 0.3705 | 2.2578 | 0.1245 | 680.3 | 3028 |
| 15_protocol_lr2e4_wide_hd64 | tessera_wide_hd64 | 5 | 3.7880 +/- 0.0071 | +0.1992 | - | -0.5321 | +0.0576 | 44.17 | 27.44 | 46.50 | 0.3701 | 2.3125 | 0.1257 | 517.5 | 4001 |
| 16_protocol_steps4000_wide_hd64 | tessera_wide_hd64 | 5 | 3.4337 +/- 0.0066 | -0.1552 | - | -0.8864 | -0.2968 | 30.99 | 30.97 | 50.84 | 0.4078 | 2.0962 | 0.1701 | 1216.5 | 3382 |
| 17_budget_lr4e4_wide_hd64 | tessera_wide_hd64 | 5 | 3.4955 +/- 0.0071 | -0.0934 | - | -0.8246 | -0.2349 | 32.97 | 29.36 | 49.53 | 0.3941 | 2.1339 | 0.1856 | 560.8 | 3685 |
| 18_budget_lr5e4_wide_hd64 | tessera_wide_hd64 | 5 | 3.4497 +/- 0.0090 | -0.0458 | - | -0.8704 | -0.2807 | 31.49 | 29.58 | 50.05 | 0.3970 | 2.1060 | 0.1785 | 646.3 | 3234 |
| 19_deepseek_mla | deepseek_mla | 5 | 3.7192 +/- 0.0193 | +0.1280 | - | -0.6009 | -0.0113 | 41.24 | 25.21 | 45.85 | 0.3553 | 2.2705 | 0.1229 | 608.7 | 3395 |
| 20_deepseek_v2 | deepseek_v2 | 5 | 3.8212 +/- 0.0222 | +0.1021 | - | -0.4988 | +0.0908 | 45.67 | 23.37 | 43.29 | 0.3352 | 2.3328 | 0.1099 | 671.1 | 3125 |
| 21_deepseek_v3 | deepseek_v3 | 5 | 3.8307 +/- 0.0171 | +0.0094 | - | -0.4894 | +0.1003 | 46.10 | 23.46 | 43.41 | 0.3352 | 2.3385 | 0.1219 | 680.5 | 3035 |
| 22_mistral_dense | mistral_dense | 5 | 3.6004 +/- 0.0172 | +0.0093 | - | -0.7197 | -0.1300 | 36.62 | 26.80 | 47.27 | 0.3706 | 2.1980 | 0.1551 | 429.4 | 4791 |
| 23_budget_wd005_wide_hd64 | tessera_wide_hd64 | 2 | 3.4653 +/- 0.0133 | +0.0156 | - | -0.8547 | -0.2651 | 31.99 | 29.53 | 49.55 | 0.3955 | 2.1155 | 0.1826 | 549.4 | 3759 |
| 24_budget_wd02_wide_hd64 | tessera_wide_hd64 | 2 | 3.4645 +/- 0.0097 | +0.0148 | - | -0.8556 | -0.2659 | 31.96 | 29.69 | 49.79 | 0.3969 | 2.1150 | 0.1621 | 629.5 | 3255 |
| 25_budget_lr6e4_wide_hd64 | tessera_wide_hd64 | 5 | 3.4295 +/- 0.0142 | -0.0202 | - | -0.8906 | -0.3009 | 30.86 | 30.14 | 50.10 | 0.4009 | 2.0936 | 0.1874 | 546.2 | 3784 |
| 26_budget_lr7e4_wide_hd64 | tessera_wide_hd64 | 5 | 3.4133 +/- 0.0086 | -0.0162 | - | -0.9068 | -0.3171 | 30.37 | 29.91 | 50.38 | 0.4005 | 2.0837 | 0.1846 | 543.5 | 3795 |
| 27_budget_lr8e4_wide_hd64 | tessera_wide_hd64 | 5 | 3.4194 +/- 0.0096 | +0.0061 | - | -0.9007 | -0.3111 | 30.55 | 29.95 | 50.07 | 0.3998 | 2.0875 | 0.1940 | 570.7 | 3607 |
| 28_budget_4l_wide_hd64 | tessera_4l_wide_hd64 | 5 | 3.3971 +/- 0.0074 | -0.0161 | - | -0.9229 | -0.3333 | 29.88 | 30.31 | 50.59 | 0.4038 | 2.0739 | 0.1951 | 549.7 | 3803 |
| 28_budget_8l_wide_hd64 | tessera_8l_wide_hd64 | 2 | 3.4422 +/- 0.0181 | +0.0289 | - | -0.8779 | -0.2882 | 31.26 | 29.57 | 49.88 | 0.3977 | 2.1014 | 0.1681 | 607.4 | 3435 |
| 29_gqa4_wide_hd64 | tessera_wide_hd64:n_kv_heads=4,ffn_hidden=267 | 2 | 3.4217 +/- 0.0074 | +0.0084 | - | -0.8984 | -0.3088 | 30.62 | 29.67 | 50.02 | 0.3990 | 2.0889 | 0.1800 | 541.1 | 3786 |
| 30_budget_wide_shared | tessera_wide_shared | 2 | 3.4385 +/- 0.0274 | +0.0252 | - | -0.8816 | -0.2919 | 31.15 | 29.81 | 50.01 | 0.3988 | 2.0991 | 0.1768 | 563.5 | 3635 |
| 31_budget_wide_hybrid | tessera_wide_hybrid | 5 | 3.3899 +/- 0.0106 | -0.0233 | - | -0.9301 | -0.3405 | 29.67 | 30.68 | 50.85 | 0.4070 | 2.0695 | 0.1666 | 659.8 | 3122 |
| 32_geglu_wide_hd64 | tessera_wide_hd64:ffn=geglu | 2 | 3.4171 +/- 0.0018 | +0.0038 | - | -0.9029 | -0.3133 | 30.48 | 30.13 | 50.25 | 0.4018 | 2.0861 | 0.1838 | 600.4 | 3414 |
| 34_mistral_tied | mistral_dense_tied | 2 | 3.6723 +/- 0.0135 | +0.0719 | - | -0.6477 | -0.0581 | 39.35 | 26.53 | 46.57 | 0.3662 | 2.2419 | 0.1295 | 717.5 | 2914 |
| 35_lowrank_emb_r64_4l | tessera_4l_wide_hd64:embedding_rank=64,ffn_hidden=694 | 2 | 3.4616 +/- 0.0116 | +0.0645 | - | -0.8584 | -0.2688 | 31.87 | 29.91 | 49.84 | 0.3984 | 2.1133 | 0.2023 | 479.6 | 4272 |
| 36_lowrank_emb_r32_4l | tessera_4l_wide_hd64:embedding_rank=32,ffn_hidden=718 | 2 | 3.5466 +/- 0.0015 | +0.1495 | - | -0.7735 | -0.1838 | 34.70 | 28.64 | 48.21 | 0.3852 | 2.1651 | 0.1776 | 482.6 | 4322 |
| 37_cross_layer_memory_bus | tessera_4l_wide_hd64:ffn_hidden=649,cross_memory_rank=32,cross_memory_source_layer=1,cross_memory_target_layer=3 | 2 | 3.3940 +/- 0.0224 | -0.0032 | - | -0.9261 | -0.3365 | 29.79 | 30.52 | 50.58 | 0.4054 | 2.0719 | 0.1754 | 474.2 | 4352 |
| 38_event_memory | tessera_4l_wide_hd64:ffn_hidden=652,event_memory_rank=16,event_memory_layer=1 | 2 | 3.4019 +/- 0.0129 | +0.0048 | - | -0.9181 | -0.3285 | 30.02 | 30.23 | 50.76 | 0.4039 | 2.0768 | 0.1868 | 485.2 | 4264 |
| 39_hierarchical_segmentation | tessera_4l_wide_hd64:ffn_hidden=654,segment_rank=16,segment_layer=1 | 2 | 3.4073 +/- 0.0010 | +0.0101 | - | -0.9128 | -0.3232 | 30.18 | 29.88 | 50.46 | 0.4012 | 2.0801 | 0.1771 | 534.2 | 3866 |
| 41_phasor_attention | tessera_4l_wide_hd64:ffn_hidden=646,phasor_rank=16,phasor_layer=1 | 2 | 3.3971 +/- 0.0232 | -0.0001 | - | -0.9230 | -0.3333 | 29.88 | 30.57 | 50.91 | 0.4067 | 2.0739 | 0.1778 | 620.0 | 3330 |
| 42_context_to_weights | tessera_4l_wide_hd64:ffn_hidden=652,hyper_rank=16,hyper_layer=1 | 2 | 3.4032 +/- 0.0122 | +0.0060 | - | -0.9169 | -0.3273 | 30.06 | 29.81 | 50.58 | 0.4018 | 2.0776 | 0.1726 | 778.9 | 2630 |
| 43_latent_branching | tessera_4l_wide_hd64:ffn_hidden=654,branch_count=4,branch_rank=8,branch_layer=1 | 2 | 3.4000 +/- 0.0004 | +0.0029 | - | -0.9200 | -0.3304 | 29.97 | 30.14 | 50.50 | 0.4031 | 2.0757 | 0.1688 | 692.8 | 2995 |
| 44_register_file | tessera_4l_wide_hd64:ffn_hidden=655,register_count=4,register_rank=8,register_layer=1 | 2 | 3.3982 +/- 0.0177 | +0.0011 | - | -0.9219 | -0.3322 | 29.91 | 30.28 | 50.67 | 0.4041 | 2.0745 | 0.1693 | 593.7 | 3450 |
| 45_cpc_aux | tessera_4l_wide_hd64:cpc_weight=0.1 | 2 | 3.3971 +/- 0.0185 | +0.0000 | - | -0.9229 | -0.3333 | 29.88 | 30.53 | 50.93 | 0.4064 | 2.0739 | 0.1963 | 529.6 | 3880 |
| 46_kwta_ffn | tessera_4l_wide_hd64:ffn=kwta,kwta_dict=985,kwta_topk=8 | 2 | 3.4977 +/- 0.0249 | +0.1006 | - | -0.8224 | -0.2327 | 33.05 | 28.22 | 48.96 | 0.3854 | 2.1353 | 0.1852 | 539.9 | 3795 |
| 47_signed_event_memory | tessera_4l_wide_hd64:ffn_hidden=649,event_memory_rank=16,event_memory_layer=1,event_memory_inhibitory=1,event_memory_lambda=1.0 | 2 | 3.3929 +/- 0.0156 | -0.0043 | - | -0.9272 | -0.3376 | 29.75 | 30.05 | 50.66 | 0.4037 | 2.0713 | 0.1905 | 578.7 | 3547 |
| 48_predictive_error_residual | tessera_4l_wide_hd64:ffn_hidden=654,delta_rank=16,delta_layer=2 | 2 | 3.3990 +/- 0.0174 | +0.0018 | - | -0.9211 | -0.3315 | 29.94 | 30.38 | 50.45 | 0.4045 | 2.0750 | 0.1649 | 464.2 | 4412 |
| 49_ortho_frames | tessera_4l_ortho | 2 | 3.3971 +/- 0.0011 | -0.0001 | - | -0.9230 | -0.3333 | 29.88 | 30.31 | 50.61 | 0.4045 | 2.0739 | 0.2154 | 423.8 | 4833 |
| 50_multiscale_ema | tessera_4l_wide_hd64:ffn_hidden=650,ema_groups=4,ema_rank=16,ema_layer=1 | 2 | 3.3967 +/- 0.0192 | -0.0004 | - | -0.9234 | -0.3337 | 29.87 | 30.43 | 50.72 | 0.4053 | 2.0736 | 0.1946 | 633.7 | 3377 |
| 51_adaptive_latent_lookahead | tessera_4l_wide_hd64_lookahead | 2 | 3.4013 +/- 0.0029 | +0.0042 | - | -0.9188 | -0.3291 | 30.00 | 30.28 | 50.74 | 0.4043 | 2.0764 | 0.1578 | 621.1 | 3348 |
| 52_write_protect_scratchpad | tessera_4l_wide_hd64:ffn_hidden=653,scratch_slots=4,scratch_rank=8,scratch_layer=1 | 2 | 3.3990 +/- 0.0023 | +0.0019 | - | -0.9211 | -0.3314 | 29.93 | 30.21 | 50.74 | 0.4041 | 2.0750 | 0.1825 | 703.8 | 2967 |
| 53_anti_experts | tessera_4l_wide_hd64_anti | 2 | 3.3968 +/- 0.0038 | -0.0004 | - | -0.9233 | -0.3337 | 29.87 | 29.95 | 50.52 | 0.4022 | 2.0737 | 0.1811 | 693.2 | 2955 |
| 54_divisive_normalization | tessera_4l_wide_hd64:ffn_hidden=656,divnorm_layers=6,divnorm_targets=3 | 2 | 3.3932 +/- 0.0115 | -0.0039 | - | -0.9269 | -0.3372 | 29.76 | 30.25 | 50.94 | 0.4050 | 2.0715 | 0.1649 | 499.9 | 4154 |
| 55_adaptive_attention_temperature | tessera_4l_wide_hd64:ffn_hidden=656,attn_temp_layers=14,attn_temp_per_query=true | 2 | 3.3994 +/- 0.0004 | +0.0023 | - | -0.9207 | -0.3310 | 29.95 | 30.30 | 50.94 | 0.4045 | 2.0753 | 0.1751 | 641.9 | 3229 |
| 56_sleep_replay | tessera_4l_wide_hd64 | 2 | 3.3999 +/- 0.0230 | +0.0028 | - | -0.9201 | -0.3305 | 29.97 | 30.25 | 50.59 | 0.4034 | 2.0756 | 0.1952 | 663.0 | 3124 |
| 57_homeostatic_synaptic_scaling | tessera_4l_wide_hd64 | 2 | 3.3975 +/- 0.0212 | +0.0004 | - | -0.9225 | -0.3329 | 29.89 | 30.06 | 50.56 | 0.4027 | 2.0741 | 0.1814 | 573.2 | 3584 |
| 58_natural_gradient | tessera_4l_wide_hd64 | 2 | 3.3830 +/- 0.0177 | -0.0142 | - | -0.9371 | -0.3475 | 29.46 | 30.80 | 51.36 | 0.4102 | 2.0652 | 0.1747 | 667.4 | 3069 |
| 59_wavelet_lifting | tessera_4l_wide_hd64:ffn_hidden=649,wavelet_rank=8,wavelet_levels=3,wavelet_layer=1 | 2 | 3.3996 +/- 0.0195 | +0.0025 | - | -0.9205 | -0.3308 | 29.96 | 30.40 | 50.67 | 0.4046 | 2.0754 | 0.1858 | 735.7 | 3002 |
| 60_morphogen_field | tessera_4l_wide_hd64:ffn_hidden=655,morphogen_rank=8,morphogen_layer=1,morphogen_steps=2,morphogen_hidden=59 | 2 | 3.3966 +/- 0.0135 | -0.0005 | - | -0.9235 | -0.3338 | 29.86 | 30.53 | 50.71 | 0.4058 | 2.0736 | 0.1697 | 651.5 | 3171 |
| 61_neuromodulation | tessera_4l_wide_hd64:ffn_hidden=655,nm_rank=4,nm_layer_mask=15,nm_beta=0.8 | 2 | 3.3998 +/- 0.0245 | +0.0026 | - | -0.9203 | -0.3306 | 29.96 | 30.40 | 50.83 | 0.4051 | 2.0755 | 0.1880 | 654.7 | 3185 |
| 62_developmental_pruning | tessera_4l_wide_hd64 | 2 | 3.4050 +/- 0.0134 | +0.0078 | - | -0.9151 | -0.3255 | 30.11 | 30.22 | 50.56 | 0.4030 | 2.0787 | 0.1710 | 593.1 | 3692 |
| 63_hamiltonian_residual | tessera_4l_wide_hd64:ffn_hidden=656,hamiltonian_rank=23,hamiltonian_layer=1,hamiltonian_steps=2,hamiltonian_eta=0.1 | 2 | 3.3885 +/- 0.0062 | -0.0086 | - | -0.9315 | -0.3419 | 29.62 | 30.23 | 50.85 | 0.4048 | 2.0686 | 0.1711 | 603.7 | 3437 |
| 64_predictive_coding_equilibrium | tessera_4l_wide_hd64:ffn_hidden=655,pc_rank=10,pc_layer=1,pc_steps=2 | 2 | 3.3984 +/- 0.0190 | +0.0012 | - | -0.9217 | -0.3321 | 29.92 | 30.07 | 50.46 | 0.4029 | 2.0746 | 0.1924 | 525.9 | 3964 |
| 65_kfac_natural_gradient | tessera_4l_wide_hd64 | 2 | 3.4691 +/- 0.0153 | +0.0720 | - | -0.8509 | -0.2613 | 32.11 | 29.92 | 49.84 | 0.3987 | 2.1178 | 0.1886 | 749.0 | 2735 |
| 66_gauge_fixing | tessera_4l_wide_hd64 | 2 | 3.4085 +/- 0.0084 | +0.0114 | - | -0.9116 | -0.3219 | 30.22 | 30.00 | 50.37 | 0.4023 | 2.0808 | 0.2013 | 494.2 | 4144 |
| 67_polyak_ema_selfdistill | tessera_4l_wide_hd64 | 5 | 3.3876 +/- 0.0089 | -0.0095 | - | -0.9324 | -0.3428 | 29.60 | 30.57 | 50.75 | 0.4057 | 2.0681 | 0.1939 | 528.0 | 3948 |
| 68_loss_importance_sampling | tessera_4l_wide_hd64 | 2 | 3.4271 +/- 0.0197 | +0.0299 | - | -0.8930 | -0.3033 | 30.79 | 30.09 | 49.77 | 0.3996 | 2.0922 | 0.1964 | 610.5 | 3397 |
| 69_multi_token_prediction | tessera_4l_wide_hd64 | 2 | 3.4277 +/- 0.0028 | +0.0305 | - | -0.8924 | -0.3027 | 30.81 | 30.28 | 50.32 | 0.4024 | 2.0925 | 0.1666 | 575.8 | 3782 |
| 70_spectral_ppmi_init | tessera_4l_wide_hd64 | 5 | 3.3802 +/- 0.0058 | -0.0170 | - | -0.9399 | -0.3503 | 29.38 | 30.50 | 50.96 | 0.4067 | 2.0635 | 0.1830 | 533.4 | 3848 |
| 71_hierarchical_softmax_spectral | tessera_4l_wide_hd64:hier_head=1 | 2 | 5.2866 +/- 0.0295 | +1.8895 | - | +0.9665 | +1.5562 | 197.72 | 11.22 | 22.20 | 0.1741 | 3.2274 | 0.0459 | 657.6 | 3115 |
| 72_lowrank_tied_head_to_ffn | tessera_4l_wide_hd64:emb_rank=96,ffn_hidden=670 | 2 | 3.4683 +/- 0.0252 | +0.0711 | - | -0.8518 | -0.2621 | 32.09 | 29.46 | 49.43 | 0.3951 | 2.1173 | 0.2016 | 622.0 | 3295 |
| 73_attention_window_realloc | tessera_4l_wide_hd64_gfirst | 2 | 3.4170 +/- 0.0212 | +0.0198 | - | -0.9031 | -0.3135 | 30.48 | 30.00 | 50.28 | 0.4012 | 2.0860 | 0.1885 | 469.4 | 4367 |
| 74_unified_associative_memory | tessera_4l_wide_hd64:uam_slots=986 | 2 | 3.6454 +/- 0.0453 | +0.2482 | - | -0.6747 | -0.0851 | 38.32 | 26.25 | 46.43 | 0.3642 | 2.2254 | 0.1339 | 1158.9 | 1784 |
| 75_attention_repulsion | tessera_4l_wide_hd64:attn_repulsion=0.2 | 2 | 3.3939 +/- 0.0040 | -0.0033 | - | -0.9262 | -0.3366 | 29.78 | 30.33 | 50.55 | 0.4047 | 2.0719 | 0.1780 | 621.1 | 3369 |
| 76_iterated_single_block | tessera_4l_wide_hd64:tie=2,ffn_hidden=1571 | 2 | 3.4437 +/- 0.0293 | +0.0466 | - | -0.8763 | -0.2867 | 31.31 | 29.71 | 49.93 | 0.3977 | 2.1023 | 0.1580 | 888.5 | 2329 |
| 77_pure_ssm_stack | tessera_4l_pure_gdn | 2 | 3.4296 +/- 0.0022 | +0.0325 | - | -0.8905 | -0.3008 | 30.87 | 29.83 | 49.83 | 0.3994 | 2.0937 | 0.1565 | 571.0 | 3587 |
| 79_riemannian_head | tessera_4l_wide_hd64:riemann_rank=16,ffn_hidden=646 | 2 | 3.4452 +/- 0.0031 | +0.0481 | - | -0.8749 | -0.2852 | 31.35 | 29.76 | 50.24 | 0.3991 | 2.1032 | 0.1687 | 558.9 | 3707 |
| 83_sketch_second_order_attention | tessera_4l_wide_hd64:attn_quad=0.1 | 2 | 3.4032 +/- 0.0155 | +0.0060 | - | -0.9169 | -0.3273 | 30.06 | 30.20 | 50.29 | 0.4031 | 2.0776 | 0.2042 | 556.3 | 3698 |
| 84_embedding_no_wd | tessera_4l_wide_hd64 | 2 | 3.3909 +/- 0.0153 | -0.0063 | - | -0.9292 | -0.3395 | 29.69 | 30.30 | 50.61 | 0.4048 | 2.0701 | 0.1830 | 610.3 | 3371 |
| 85_layer_order_2l2g | tessera_4l_wide_hd64_2l2g | 2 | 3.4136 +/- 0.0266 | +0.0165 | - | -0.9064 | -0.3168 | 30.38 | 30.11 | 50.24 | 0.4014 | 2.0840 | 0.1897 | 538.4 | 3804 |
| 86_small_dropout | tessera_4l_wide_hd64 | 2 | 3.4169 +/- 0.0091 | +0.0197 | - | -0.9032 | -0.3136 | 30.47 | 29.84 | 50.25 | 0.4003 | 2.0859 | 0.1638 | 632.2 | 3240 |
| 87_combined_70_67 | tessera_4l_wide_hd64 | 5 | 3.3682 +/- 0.0062 | -0.0290 | - | -0.9519 | -0.3623 | 29.03 | 30.87 | 51.02 | 0.4088 | 2.0562 | 0.1829 | 507.8 | 4190 |
| 88_qwen35_both | qwen35 | 2 | 3.7592 +/- 0.0242 | - | -0.5388 | -0.5609 | +0.0287 | 42.92 | 25.16 | 45.14 | 0.3510 | 2.2949 | 0.1137 | 184.4 | 11149 |
| 88_qwen35_control | qwen35 | 5 | 3.7929 +/- 0.0219 | - | -0.5051 | -0.5272 | +0.0625 | 44.39 | 24.25 | 44.38 | 0.3436 | 2.3155 | 0.1182 | 164.6 | 12450 |
| 88_qwen35_ema | qwen35 | 2 | 3.7920 +/- 0.0199 | - | -0.5060 | -0.5281 | +0.0615 | 44.35 | 24.48 | 44.41 | 0.3453 | 2.3149 | 0.1216 | 179.4 | 11423 |
| 88_qwen35_ppmi | qwen35 | 5 | 3.7611 +/- 0.0284 | - | -0.5369 | -0.5590 | +0.0307 | 43.01 | 24.90 | 44.93 | 0.3494 | 2.2961 | 0.1081 | 171.6 | 11998 |
| 89_gemma3_both | gemma3 | 5 | 3.3660 +/- 0.0119 | - | -0.2226 | -0.9541 | -0.3644 | 28.96 | 30.74 | 50.88 | 0.4082 | 2.0549 | 0.2006 | 569.7 | 3609 |
| 89_gemma3_control | gemma3 | 5 | 3.4040 +/- 0.0151 | - | -0.1846 | -0.9161 | -0.3264 | 30.09 | 30.20 | 50.54 | 0.4027 | 2.0781 | 0.1920 | 520.1 | 3962 |
| 89_gemma3_ema | gemma3 | 5 | 3.3976 +/- 0.0141 | - | -0.1910 | -0.9225 | -0.3328 | 29.90 | 30.44 | 50.48 | 0.4040 | 2.0742 | 0.1897 | 538.7 | 3834 |
| 89_gemma3_ppmi | gemma3 | 5 | 3.3760 +/- 0.0108 | - | -0.2126 | -0.9441 | -0.3544 | 29.26 | 30.64 | 50.80 | 0.4071 | 2.0610 | 0.2023 | 522.7 | 3939 |
| 90_gemma4_both | gemma4 | 5 | 3.5280 +/- 0.0157 | - | -0.5049 | -0.7921 | -0.2024 | 34.06 | 28.84 | 48.48 | 0.3870 | 2.1538 | 0.1506 | 341.9 | 6003 |
| 90_gemma4_control | gemma4 | 5 | 3.5590 +/- 0.0159 | - | -0.4739 | -0.7610 | -0.1714 | 35.13 | 28.20 | 48.01 | 0.3814 | 2.1727 | 0.1607 | 340.5 | 6029 |
| 90_gemma4_ema | gemma4 | 2 | 3.5598 +/- 0.0180 | - | -0.4731 | -0.7603 | -0.1706 | 35.16 | 27.98 | 48.05 | 0.3800 | 2.1732 | 0.1631 | 370.4 | 5530 |
| 90_gemma4_ppmi | gemma4 | 5 | 3.5272 +/- 0.0173 | - | -0.5057 | -0.7929 | -0.2032 | 34.03 | 28.77 | 48.49 | 0.3870 | 2.1533 | 0.1534 | 328.1 | 6252 |
| 91_gemma4_wide | gemma4_wide | 5 | 3.7117 +/- 0.0202 | - | - | -0.6084 | -0.0188 | 40.93 | 27.35 | 46.93 | 0.3712 | 2.2659 | 0.1143 | 722.7 | 2918 |

## Per-seed val loss

| experiment | s1234 | s1235 | s1236 | s1237 | s1238 | mean | std |
|---|---:|---:|---:|---:|---:|---:|---:|
| 01_vnorm_off | 4.31711 | 4.31536 | 4.33149 | 4.31968 | 4.31674 | 4.32008 | 0.00657 |
| 02_long_vnorm_off | 4.27260 | 4.25212 | 4.26313 | 4.26244 | 4.25875 | 4.26181 | 0.00745 |
| 03_shared_vnorm_off | 4.28798 | 4.27645 | 4.27461 | 4.30063 | 4.28843 | 4.28562 | 0.01054 |
| 04_sandwich_norm | 4.27551 | 4.25844 | 4.27872 | 4.28674 | 4.25024 | 4.26993 | 0.01509 |
| 05_softcap | 4.31931 | 4.31958 | 4.33330 | 4.32280 | 4.32201 | 4.32340 | 0.00574 |
| 06_local_window | 4.31730 | 4.31683 | 4.32252 | 4.32382 | 4.31849 | 4.31979 | 0.00318 |
| 07_tessera_6l | 4.29538 | 4.26644 | 4.27772 | 4.27764 | 4.26932 | 4.27730 | 0.01128 |
| 08_long_sandwich | 4.18491 | 4.19623 | 4.20007 | 4.20338 | 4.16862 | 4.19064 | 0.01414 |
| 09_shared_sandwich | 4.26106 | 4.25246 | 4.26252 | 4.26866 | 4.24319 | 4.25758 | 0.00991 |
| 10_wide_sandwich | 3.71711 | 3.68563 | 3.76413 | 3.72304 | 3.72526 | 3.72303 | 0.02796 |
| 11_wide_long_sandwich | 3.62780 | 3.60561 | 3.64395 | 3.62692 | 3.63955 | 3.62877 | 0.01489 |
| 12_wide_long_hd64 | 3.59101 | 3.57858 | 3.58360 | 3.60553 | 3.59702 | 3.59115 | 0.01068 |
| 13_protocol_clip5_wide_hd64 | 3.58896 | 3.58898 | 3.58559 | 3.58853 | 3.59219 | 3.58885 | 0.00234 |
| 14_protocol_fullval_wide_hd64 | 3.68992 | 3.68207 | 3.68813 | 3.68362 | 3.68009 | 3.68477 | 0.00413 |
| 15_protocol_lr2e4_wide_hd64 | 3.79111 | 3.78859 | 3.78254 | 3.77995 | 3.79791 | 3.78802 | 0.00712 |
| 16_protocol_steps4000_wide_hd64 | 3.42529 | 3.43809 | 3.42801 | 3.43645 | 3.44052 | 3.43367 | 0.00664 |
| 17_budget_lr4e4_wide_hd64 | 3.49131 | 3.48852 | 3.49132 | 3.50293 | 3.50336 | 3.49549 | 0.00708 |
| 18_budget_lr5e4_wide_hd64 | 3.44116 | 3.45652 | 3.45165 | 3.45970 | 3.43957 | 3.44972 | 0.00903 |
| 19_deepseek_mla | 3.73525 | 3.68944 | 3.71845 | 3.73731 | 3.71531 | 3.71915 | 0.01928 |
| 20_deepseek_v2 | 3.85310 | 3.79503 | 3.82036 | 3.80764 | 3.83004 | 3.82123 | 0.02217 |
| 21_deepseek_v3 | 3.84431 | 3.80307 | 3.84311 | 3.82553 | 3.83737 | 3.83068 | 0.01713 |
| 22_mistral_dense | 3.60378 | 3.59339 | 3.58471 | 3.62861 | 3.59155 | 3.60041 | 0.01718 |
| 23_budget_wd005_wide_hd64 | 3.45595 | 3.47472 | - | - | - | 3.46534 | 0.01327 |
| 24_budget_wd02_wide_hd64 | 3.45763 | 3.47136 | - | - | - | 3.46450 | 0.00971 |
| 25_budget_lr6e4_wide_hd64 | 3.45262 | 3.42020 | 3.41674 | 3.43261 | 3.42536 | 3.42951 | 0.01424 |
| 26_budget_lr7e4_wide_hd64 | 3.42560 | 3.41806 | 3.41174 | 3.40573 | 3.40533 | 3.41329 | 0.00862 |
| 27_budget_lr8e4_wide_hd64 | 3.40792 | 3.42511 | 3.41868 | 3.43222 | 3.41294 | 3.41937 | 0.00963 |
| 28_budget_4l_wide_hd64 | 3.39530 | 3.38752 | 3.39431 | 3.40689 | 3.40171 | 3.39715 | 0.00741 |
| 28_budget_8l_wide_hd64 | 3.45498 | 3.42945 | - | - | - | 3.44222 | 0.01805 |
| 29_gqa4_wide_hd64 | 3.41641 | 3.42690 | - | - | - | 3.42166 | 0.00742 |
| 30_budget_wide_shared | 3.45791 | 3.41913 | - | - | - | 3.43852 | 0.02742 |
| 31_budget_wide_hybrid | 3.39775 | 3.37224 | 3.39497 | 3.38786 | 3.39690 | 3.38994 | 0.01063 |
| 32_geglu_wide_hd64 | 3.41587 | 3.41839 | - | - | - | 3.41713 | 0.00178 |
| 34_mistral_tied | 3.68187 | 3.66281 | - | - | - | 3.67234 | 0.01348 |
| 35_lowrank_emb_r64_4l | 3.46982 | 3.45346 | - | - | - | 3.46164 | 0.01157 |
| 36_lowrank_emb_r32_4l | 3.54764 | 3.54556 | - | - | - | 3.54660 | 0.00147 |
| 37_cross_layer_memory_bus | 3.40979 | 3.37815 | - | - | - | 3.39397 | 0.02237 |
| 38_event_memory | 3.41106 | 3.39283 | - | - | - | 3.40195 | 0.01289 |
| 39_hierarchical_segmentation | 3.40799 | 3.40653 | - | - | - | 3.40726 | 0.00103 |
| 41_phasor_attention | 3.41347 | 3.38070 | - | - | - | 3.39709 | 0.02317 |
| 42_context_to_weights | 3.41180 | 3.39452 | - | - | - | 3.40316 | 0.01222 |
| 43_latent_branching | 3.39979 | 3.40030 | - | - | - | 3.40005 | 0.00036 |
| 44_register_file | 3.41072 | 3.38573 | - | - | - | 3.39823 | 0.01767 |
| 45_cpc_aux | 3.41023 | 3.38406 | - | - | - | 3.39715 | 0.01850 |
| 46_kwta_ffn | 3.51532 | 3.48011 | - | - | - | 3.49772 | 0.02490 |
| 47_signed_event_memory | 3.40393 | 3.38181 | - | - | - | 3.39287 | 0.01564 |
| 48_predictive_error_residual | 3.41126 | 3.38667 | - | - | - | 3.39897 | 0.01739 |
| 49_ortho_frames | 3.39787 | 3.39632 | - | - | - | 3.39710 | 0.00110 |
| 50_multiscale_ema | 3.41030 | 3.38312 | - | - | - | 3.39671 | 0.01922 |
| 51_adaptive_latent_lookahead | 3.39924 | 3.40336 | - | - | - | 3.40130 | 0.00291 |
| 52_write_protect_scratchpad | 3.40066 | 3.39739 | - | - | - | 3.39903 | 0.00231 |
| 53_anti_experts | 3.39948 | 3.39407 | - | - | - | 3.39678 | 0.00383 |
| 54_divisive_normalization | 3.40134 | 3.38509 | - | - | - | 3.39322 | 0.01149 |
| 55_adaptive_attention_temperature | 3.39971 | 3.39911 | - | - | - | 3.39941 | 0.00042 |
| 56_sleep_replay | 3.41621 | 3.38368 | - | - | - | 3.39995 | 0.02300 |
| 57_homeostatic_synaptic_scaling | 3.41250 | 3.38258 | - | - | - | 3.39754 | 0.02116 |
| 58_natural_gradient | 3.39551 | 3.37042 | - | - | - | 3.38297 | 0.01774 |
| 59_wavelet_lifting | 3.41339 | 3.38584 | - | - | - | 3.39962 | 0.01948 |
| 60_morphogen_field | 3.40617 | 3.38705 | - | - | - | 3.39661 | 0.01352 |
| 61_neuromodulation | 3.41710 | 3.38246 | - | - | - | 3.39978 | 0.02449 |
| 62_developmental_pruning | 3.41441 | 3.39553 | - | - | - | 3.40497 | 0.01335 |
| 63_hamiltonian_residual | 3.39289 | 3.38417 | - | - | - | 3.38853 | 0.00617 |
| 64_predictive_coding_equilibrium | 3.41183 | 3.38492 | - | - | - | 3.39838 | 0.01903 |
| 65_kfac_natural_gradient | 3.47996 | 3.45832 | - | - | - | 3.46914 | 0.01530 |
| 66_gauge_fixing | 3.41447 | 3.40257 | - | - | - | 3.40852 | 0.00841 |
| 67_polyak_ema_selfdistill | 3.38634 | 3.37493 | 3.38563 | 3.39899 | 3.39233 | 3.38764 | 0.00892 |
| 68_loss_importance_sampling | 3.44103 | 3.41314 | - | - | - | 3.42709 | 0.01972 |
| 69_multi_token_prediction | 3.42965 | 3.42573 | - | - | - | 3.42769 | 0.00277 |
| 70_spectral_ppmi_init | 3.37664 | 3.38370 | 3.38805 | 3.37911 | 3.37326 | 3.38015 | 0.00583 |
| 71_hierarchical_softmax_spectral | 5.30749 | 5.26575 | - | - | - | 5.28662 | 0.02951 |
| 72_lowrank_tied_head_to_ffn | 3.48611 | 3.45046 | - | - | - | 3.46829 | 0.02521 |
| 73_attention_window_realloc | 3.43192 | 3.40200 | - | - | - | 3.41696 | 0.02116 |
| 74_unified_associative_memory | 3.67742 | 3.61331 | - | - | - | 3.64537 | 0.04533 |
| 75_attention_repulsion | 3.39669 | 3.39102 | - | - | - | 3.39386 | 0.00401 |
| 76_iterated_single_block | 3.46448 | 3.42299 | - | - | - | 3.44374 | 0.02934 |
| 77_pure_ssm_stack | 3.42809 | 3.43115 | - | - | - | 3.42962 | 0.00216 |
| 79_riemannian_head | 3.44738 | 3.44303 | - | - | - | 3.44521 | 0.00308 |
| 83_sketch_second_order_attention | 3.41410 | 3.39223 | - | - | - | 3.40317 | 0.01546 |
| 84_embedding_no_wd | 3.40171 | 3.38007 | - | - | - | 3.39089 | 0.01530 |
| 85_layer_order_2l2g | 3.43247 | 3.39481 | - | - | - | 3.41364 | 0.02663 |
| 86_small_dropout | 3.42330 | 3.41041 | - | - | - | 3.41686 | 0.00911 |
| 87_combined_70_67 | 3.36331 | 3.36930 | 3.37670 | 3.37042 | 3.36107 | 3.36816 | 0.00619 |
| 88_qwen35_both | 3.77626 | 3.74206 | - | - | - | 3.75916 | 0.02418 |
| 88_qwen35_control | 3.79934 | 3.76705 | 3.82296 | 3.77654 | 3.79850 | 3.79288 | 0.02186 |
| 88_qwen35_ema | 3.80601 | 3.77789 | - | - | - | 3.79195 | 0.01988 |
| 88_qwen35_ppmi | 3.76992 | 3.73237 | 3.80582 | 3.75141 | 3.74596 | 3.76110 | 0.02840 |
| 89_gemma3_both | 3.36863 | 3.35553 | 3.37173 | 3.35264 | 3.38155 | 3.36602 | 0.01193 |
| 89_gemma3_control | 3.41946 | 3.40500 | 3.39449 | 3.41709 | 3.38385 | 3.40398 | 0.01507 |
| 89_gemma3_ema | 3.41525 | 3.39429 | 3.38906 | 3.40858 | 3.38092 | 3.39762 | 0.01409 |
| 89_gemma3_ppmi | 3.37644 | 3.36659 | 3.37911 | 3.36565 | 3.39224 | 3.37601 | 0.01083 |
| 90_gemma4_both | 3.53920 | 3.51722 | 3.54091 | 3.53698 | 3.50569 | 3.52800 | 0.01571 |
| 90_gemma4_control | 3.56726 | 3.54171 | 3.54443 | 3.57935 | 3.56241 | 3.55903 | 0.01585 |
| 90_gemma4_ema | 3.57255 | 3.54710 | - | - | - | 3.55983 | 0.01800 |
| 90_gemma4_ppmi | 3.54214 | 3.51379 | 3.53534 | 3.54081 | 3.50401 | 3.52722 | 0.01726 |
| 91_gemma4_wide | 3.73381 | 3.69771 | 3.73189 | 3.70565 | 3.68920 | 3.71165 | 0.02022 |

## Reference anchors (frozen, 5 seeds)

| preset | val loss mean +/- std |
|---|---:|
| gemma1 | 4.0370 +/- 0.0159 |
| gemma2 | 3.7304 +/- 0.0219 |
| gemma3 | 3.5886 +/- 0.0098 |
| gemma4 | 4.0329 +/- 0.0231 |
| qwen2 | 4.3710 +/- 0.0064 |
| qwen3 | 4.3201 +/- 0.0066 |
| qwen35 | 4.2980 +/- 0.0111 |
| tessera | 4.4135 +/- 0.0104 |
| tessera_long | 4.3664 +/- 0.0087 |
| tessera_shared | 4.3563 +/- 0.0067 |
| tessera_hybrid | 4.2927 +/- 0.0113 |

## Verification

- runs: 310
- experiments: 95 (01_vnorm_off, 02_long_vnorm_off, 03_shared_vnorm_off, 04_sandwich_norm, 05_softcap, 06_local_window, 07_tessera_6l, 08_long_sandwich, 09_shared_sandwich, 10_wide_sandwich, 11_wide_long_sandwich, 12_wide_long_hd64, 13_protocol_clip5_wide_hd64, 14_protocol_fullval_wide_hd64, 15_protocol_lr2e4_wide_hd64, 16_protocol_steps4000_wide_hd64, 17_budget_lr4e4_wide_hd64, 18_budget_lr5e4_wide_hd64, 19_deepseek_mla, 20_deepseek_v2, 21_deepseek_v3, 22_mistral_dense, 23_budget_wd005_wide_hd64, 24_budget_wd02_wide_hd64, 25_budget_lr6e4_wide_hd64, 26_budget_lr7e4_wide_hd64, 27_budget_lr8e4_wide_hd64, 28_budget_4l_wide_hd64, 28_budget_8l_wide_hd64, 29_gqa4_wide_hd64, 30_budget_wide_shared, 31_budget_wide_hybrid, 32_geglu_wide_hd64, 34_mistral_tied, 35_lowrank_emb_r64_4l, 36_lowrank_emb_r32_4l, 37_cross_layer_memory_bus, 38_event_memory, 39_hierarchical_segmentation, 41_phasor_attention, 42_context_to_weights, 43_latent_branching, 44_register_file, 45_cpc_aux, 46_kwta_ffn, 47_signed_event_memory, 48_predictive_error_residual, 49_ortho_frames, 50_multiscale_ema, 51_adaptive_latent_lookahead, 52_write_protect_scratchpad, 53_anti_experts, 54_divisive_normalization, 55_adaptive_attention_temperature, 56_sleep_replay, 57_homeostatic_synaptic_scaling, 58_natural_gradient, 59_wavelet_lifting, 60_morphogen_field, 61_neuromodulation, 62_developmental_pruning, 63_hamiltonian_residual, 64_predictive_coding_equilibrium, 65_kfac_natural_gradient, 66_gauge_fixing, 67_polyak_ema_selfdistill, 68_loss_importance_sampling, 69_multi_token_prediction, 70_spectral_ppmi_init, 71_hierarchical_softmax_spectral, 72_lowrank_tied_head_to_ffn, 73_attention_window_realloc, 74_unified_associative_memory, 75_attention_repulsion, 76_iterated_single_block, 77_pure_ssm_stack, 79_riemannian_head, 83_sketch_second_order_attention, 84_embedding_no_wd, 85_layer_order_2l2g, 86_small_dropout, 87_combined_70_67, 88_qwen35_both, 88_qwen35_control, 88_qwen35_ema, 88_qwen35_ppmi, 89_gemma3_both, 89_gemma3_control, 89_gemma3_ema, 89_gemma3_ppmi, 90_gemma4_both, 90_gemma4_control, 90_gemma4_ema, 90_gemma4_ppmi, 91_gemma4_wide)
- missing or empty required artifacts: 4
- required per run: `<exp>_s<seed>.llmw`, `.resume`, `.metrics.json`, `.history.csv`, `.validation.csv`, `.layers.csv`, `train.log`

Full data: `summary.csv` (per seed), `summary_by_experiment.csv` (aggregates + deltas), experiment dirs `results/tessera_progress/<exp>/seed_<seed>/`.