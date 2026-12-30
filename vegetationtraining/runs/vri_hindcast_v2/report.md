# Experiment report: vri_hindcast_v2

Gate: **FAILED**

| Check | Value | Threshold | Pass |
|---|---:|---:|:--:|
| land-cover macro-F1 gain over persistence (backtest) | 0.022 | 0.030 | NO |
| crown-closure MAE no worse than persistence (backtest) | -3.371 | 0.000 | yes |
| crown-closure MAE improves on disturbed pairs | -12.289 | 0.000 | yes |

## bclcs_l2 (multiclass, key metric: macro_f1; backtest, test split)

| Stratum | n | Persistence | Model |
|---|---:|---:|---:|
| overall | 131926 | 0.729 | 0.751 |
| disturbed=undisturbed | 110524 | 0.788 | 0.796 |
| disturbed=disturbed | 21402 | 0.216 | 0.337 |
| delta_bucket=11-15 | 47050 | 0.692 | 0.721 |
| delta_bucket=16+ | 26552 | 0.638 | 0.671 |
| delta_bucket=6-10 | 41444 | 0.767 | 0.785 |
| delta_bucket=1-5 | 16880 | 0.875 | 0.883 |
| label_vintage=survey_before_t | 128299 | 0.731 | 0.754 |
| label_vintage=survey_at_or_after_t | 961 | 0.635 | 0.660 |
| label_vintage=missing_ref | 2666 | 0.548 | 0.579 |
| ref_year_updated=not_updated | 120566 | 0.726 | 0.748 |
| ref_year_updated=updated | 11360 | 0.785 | 0.798 |
| sensor=LT05+LE07 | 131926 | 0.729 | 0.751 |
| cover_grp=TC | 59006 | 0.248 | 0.302 |
| cover_grp=non_treed_veg | 33462 | 0.260 | 0.316 |
| cover_grp=TM | 18316 | 0.250 | 0.275 |
| cover_grp=non_veg_land | 6575 | 0.302 | 0.292 |
| cover_grp=TB | 12781 | 0.251 | 0.270 |
| cover_grp=water | 1770 | 0.259 | 0.250 |
| age_grp=young_0_30 | 22653 | 0.412 | 0.454 |
| age_grp=mature_31_100 | 45027 | 0.717 | 0.727 |
| age_grp=non_treed | 15448 | 0.657 | 0.726 |
| age_grp=old_gt_100 | 48798 | 0.756 | 0.770 |

## bclcs_l4 (multiclass, key metric: macro_f1; backtest, test split)

| Stratum | n | Persistence | Model |
|---|---:|---:|---:|
| overall | 129974 | 0.566 | 0.602 |
| disturbed=undisturbed | 108613 | 0.614 | 0.641 |
| disturbed=disturbed | 21361 | 0.137 | 0.211 |
| delta_bucket=11-15 | 46355 | 0.518 | 0.557 |
| delta_bucket=16+ | 26153 | 0.385 | 0.421 |
| delta_bucket=6-10 | 40828 | 0.693 | 0.724 |
| delta_bucket=1-5 | 16638 | 0.868 | 0.859 |
| label_vintage=survey_before_t | 126736 | 0.569 | 0.602 |
| label_vintage=survey_at_or_after_t | 824 | 0.595 | 0.638 |
| label_vintage=missing_ref | 2414 | 0.356 | 0.414 |
| ref_year_updated=not_updated | 118722 | 0.558 | 0.596 |
| ref_year_updated=updated | 11252 | 0.718 | 0.702 |
| sensor=LT05+LE07 | 129974 | 0.566 | 0.602 |
| cover_grp=TC | 58942 | 0.094 | 0.109 |
| cover_grp=non_treed_veg | 33402 | 0.374 | 0.407 |
| cover_grp=TM | 18304 | 0.103 | 0.132 |
| cover_grp=non_veg_land | 6539 | 0.274 | 0.284 |
| cover_grp=TB | 12758 | 0.097 | 0.114 |
| cover_grp=water | 29 | 0.111 | 0.086 |
| age_grp=young_0_30 | 22579 | 0.423 | 0.439 |
| age_grp=mature_31_100 | 44846 | 0.641 | 0.614 |
| age_grp=non_treed | 14001 | 0.507 | 0.557 |
| age_grp=old_gt_100 | 48548 | 0.639 | 0.664 |

## opening (binary, key metric: macro_f1; backtest, test split)

| Stratum | n | Persistence | Model |
|---|---:|---:|---:|
| overall | 136353 | 0.803 | 0.880 |
| disturbed=undisturbed | 113549 | 1.000 | 0.937 |
| disturbed=disturbed | 22804 | 0.047 | 0.552 |
| delta_bucket=11-15 | 48738 | 0.765 | 0.865 |
| delta_bucket=16+ | 27665 | 0.733 | 0.840 |
| delta_bucket=6-10 | 42827 | 0.831 | 0.894 |
| delta_bucket=1-5 | 17123 | 0.922 | 0.949 |
| label_vintage=survey_before_t | 131154 | 0.807 | 0.884 |
| label_vintage=survey_at_or_after_t | 1372 | 0.701 | 0.809 |
| label_vintage=missing_ref | 3827 | 0.676 | 0.770 |
| ref_year_updated=not_updated | 124915 | 0.803 | 0.878 |
| ref_year_updated=updated | 11438 | 0.801 | 0.901 |
| sensor=LT05+LE07 | 136353 | 0.803 | 0.880 |
| cover_grp=TC | 61286 | 0.834 | 0.890 |
| cover_grp=non_treed_veg | 34563 | 0.746 | 0.864 |
| cover_grp=TM | 18772 | 0.827 | 0.876 |
| cover_grp=non_veg_land | 6870 | 0.693 | 0.851 |
| cover_grp=TB | 12994 | 0.831 | 0.871 |
| cover_grp=water | 1852 | 0.679 | 0.746 |
| age_grp=young_0_30 | 23851 | 0.631 | 0.727 |
| age_grp=mature_31_100 | 45986 | 0.853 | 0.899 |
| age_grp=non_treed | 16393 | 0.698 | 0.840 |
| age_grp=old_gt_100 | 50123 | 0.822 | 0.856 |

## crown_closure (reg, key metric: mae; backtest, test split)

| Stratum | n | Persistence | Model |
|---|---:|---:|---:|
| overall | 109605 | 11.761 | 8.390 |
| disturbed=undisturbed | 93297 | 9.015 | 7.203 |
| disturbed=disturbed | 16308 | 27.469 | 15.181 |
| delta_bucket=11-15 | 38829 | 13.735 | 9.538 |
| delta_bucket=16+ | 21457 | 16.633 | 10.965 |
| delta_bucket=6-10 | 34578 | 9.590 | 7.291 |
| delta_bucket=1-5 | 14741 | 4.563 | 4.196 |
| label_vintage=survey_before_t | 109352 | 11.729 | 8.380 |
| label_vintage=missing_ref | 202 | 26.842 | 13.544 |
| label_vintage=survey_at_or_after_t | 51 | 20.549 | 9.604 |
| ref_year_updated=not_updated | 99310 | 11.980 | 8.495 |
| ref_year_updated=updated | 10295 | 9.654 | 7.373 |
| sensor=LT05+LE07 | 109605 | 11.761 | 8.390 |
| cover_grp=TC | 55197 | 10.624 | 7.431 |
| cover_grp=non_treed_veg | 21955 | 14.943 | 9.804 |
| cover_grp=TM | 17414 | 11.697 | 9.139 |
| cover_grp=non_veg_land | 2746 | 17.304 | 10.077 |
| cover_grp=TB | 12023 | 10.192 | 8.833 |
| cover_grp=water | 267 | 3.052 | 4.364 |
| age_grp=young_0_30 | 20237 | 19.220 | 11.194 |
| age_grp=mature_31_100 | 41744 | 10.561 | 8.366 |
| age_grp=non_treed | 2988 | 27.630 | 16.612 |
| age_grp=old_gt_100 | 44636 | 8.440 | 6.591 |

## proj_height_1 (reg, key metric: mae; backtest, test split)

| Stratum | n | Persistence | Model |
|---|---:|---:|---:|
| overall | 107600 | 4.644 | 3.271 |
| disturbed=undisturbed | 91729 | 3.540 | 2.791 |
| disturbed=disturbed | 15871 | 11.025 | 6.048 |
| delta_bucket=11-15 | 38149 | 5.305 | 3.674 |
| delta_bucket=16+ | 20851 | 6.566 | 4.468 |
| delta_bucket=6-10 | 34037 | 3.892 | 2.829 |
| delta_bucket=1-5 | 14563 | 1.921 | 1.538 |
| label_vintage=survey_before_t | 107379 | 4.637 | 3.269 |
| label_vintage=missing_ref | 178 | 8.571 | 4.020 |
| label_vintage=survey_at_or_after_t | 43 | 6.180 | 5.101 |
| ref_year_updated=not_updated | 97373 | 4.724 | 3.342 |
| ref_year_updated=updated | 10227 | 3.889 | 2.600 |
| sensor=LT05+LE07 | 107600 | 4.644 | 3.271 |
| cover_grp=TC | 54723 | 4.071 | 2.958 |
| cover_grp=non_treed_veg | 21081 | 6.053 | 3.903 |
| cover_grp=TM | 17042 | 4.605 | 3.355 |
| cover_grp=non_veg_land | 2733 | 9.077 | 4.741 |
| cover_grp=TB | 11766 | 3.890 | 3.176 |
| cover_grp=water | 252 | 1.158 | 1.234 |
| age_grp=young_0_30 | 19896 | 7.610 | 4.686 |
| age_grp=mature_31_100 | 41206 | 4.102 | 2.896 |
| age_grp=non_treed | 2081 | 15.624 | 6.721 |
| age_grp=old_gt_100 | 44417 | 3.305 | 2.824 |

## basal_area (reg, key metric: mae; backtest, test split)

| Stratum | n | Persistence | Model |
|---|---:|---:|---:|
| overall | 82340 | 8.334 | 5.962 |
| disturbed=undisturbed | 74505 | 7.446 | 5.474 |
| disturbed=disturbed | 7835 | 16.776 | 10.603 |
| delta_bucket=6-10 | 25797 | 6.966 | 5.212 |
| delta_bucket=16+ | 15583 | 12.090 | 8.246 |
| delta_bucket=11-15 | 28815 | 9.769 | 6.789 |
| delta_bucket=1-5 | 12145 | 3.014 | 2.659 |
| label_vintage=survey_before_t | 81951 | 8.318 | 5.941 |
| label_vintage=missing_ref | 269 | 12.441 | 10.097 |
| label_vintage=survey_at_or_after_t | 120 | 9.874 | 11.122 |
| ref_year_updated=not_updated | 75737 | 8.506 | 6.060 |
| ref_year_updated=updated | 6603 | 6.362 | 4.832 |
| sensor=LT05+LE07 | 82340 | 8.334 | 5.962 |
| cover_grp=TC | 42974 | 8.480 | 5.940 |
| cover_grp=non_treed_veg | 13641 | 7.307 | 5.663 |
| cover_grp=TM | 13482 | 9.037 | 6.277 |
| cover_grp=non_veg_land | 2138 | 10.018 | 7.865 |
| cover_grp=TB | 9845 | 7.927 | 5.692 |
| cover_grp=water | 257 | 3.276 | 3.483 |
| age_grp=young_0_30 | 8743 | 12.461 | 6.759 |
| age_grp=mature_31_100 | 33146 | 8.784 | 6.083 |
| age_grp=non_treed | 2275 | 15.150 | 11.731 |
| age_grp=old_gt_100 | 38176 | 6.591 | 5.330 |

## live_stand_vol_125 (reg, key metric: mae; backtest, test split)

| Stratum | n | Persistence | Model |
|---|---:|---:|---:|
| overall | 68813 | 63.159 | 51.689 |
| disturbed=undisturbed | 63009 | 59.856 | 49.096 |
| disturbed=disturbed | 5804 | 99.012 | 79.846 |
| delta_bucket=11-15 | 24584 | 69.534 | 56.370 |
| delta_bucket=16+ | 13840 | 90.902 | 70.650 |
| delta_bucket=6-10 | 21382 | 52.962 | 45.463 |
| delta_bucket=1-5 | 9007 | 27.333 | 24.560 |
| label_vintage=survey_before_t | 68684 | 63.112 | 51.646 |
| label_vintage=missing_ref | 109 | 96.812 | 80.545 |
| label_vintage=survey_at_or_after_t | 20 | 41.466 | 42.539 |
| ref_year_updated=not_updated | 62208 | 64.126 | 52.249 |
| ref_year_updated=updated | 6605 | 54.050 | 46.417 |
| sensor=LT05+LE07 | 68813 | 63.159 | 51.689 |
| cover_grp=TC | 36713 | 68.499 | 57.361 |
| cover_grp=non_treed_veg | 8691 | 49.754 | 42.973 |
| cover_grp=TM | 12881 | 67.941 | 52.361 |
| cover_grp=non_veg_land | 1081 | 43.271 | 43.024 |
| cover_grp=TB | 9278 | 51.041 | 38.194 |
| cover_grp=water | 166 | 20.825 | 13.277 |
| age_grp=young_0_30 | 4376 | 76.359 | 57.599 |
| age_grp=mature_31_100 | 27986 | 67.243 | 48.155 |
| age_grp=non_treed | 596 | 134.654 | 106.514 |
| age_grp=old_gt_100 | 35855 | 57.171 | 52.815 |

## proj_age_1 (reg, key metric: mae; backtest, test split)

| Stratum | n | Persistence | Model |
|---|---:|---:|---:|
| overall | 107522 | 24.887 | 22.285 |
| disturbed=undisturbed | 91651 | 19.387 | 19.749 |
| disturbed=disturbed | 15871 | 56.649 | 36.930 |
| delta_bucket=11-15 | 38129 | 28.280 | 25.361 |
| delta_bucket=16+ | 20851 | 37.130 | 30.847 |
| delta_bucket=6-10 | 34005 | 20.451 | 19.133 |
| delta_bucket=1-5 | 14537 | 8.805 | 9.310 |
| label_vintage=survey_before_t | 107301 | 24.842 | 22.280 |
| label_vintage=missing_ref | 178 | 51.893 | 23.830 |
| label_vintage=survey_at_or_after_t | 43 | 25.907 | 28.493 |
| ref_year_updated=not_updated | 97295 | 25.785 | 22.869 |
| ref_year_updated=updated | 10227 | 16.349 | 16.727 |
| sensor=LT05+LE07 | 107522 | 24.887 | 22.285 |
| cover_grp=TC | 54643 | 23.566 | 22.329 |
| cover_grp=non_treed_veg | 21081 | 32.544 | 25.581 |
| cover_grp=TM | 17042 | 19.920 | 18.915 |
| cover_grp=non_veg_land | 2733 | 50.183 | 31.347 |
| cover_grp=TB | 11768 | 19.162 | 19.293 |
| cover_grp=water | 252 | 0.143 | 6.636 |
| age_grp=young_0_30 | 19898 | 28.736 | 24.133 |
| age_grp=mature_31_100 | 41206 | 16.292 | 18.070 |
| age_grp=non_treed | 2001 | 105.700 | 51.467 |
| age_grp=old_gt_100 | 44417 | 27.497 | 24.052 |
