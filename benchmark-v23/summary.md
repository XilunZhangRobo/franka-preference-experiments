# Benchmark v2 (5-Axis) Evaluation Summary
- Scored trials: **816** | Pending in Sol bridge: **0**

## `cold_gate::empty`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_desk` | 0 / 4 | 4 / 8 | 8 / 8 | 13,041 |
| `axis1_screwdriver` | 0 / 6 | 3 / 12 | 10 / 12 | 13,029 |
| `axis2_canister` | 0 / 4 | 0 / 8 | 8 / 8 | 13,029 |
| `axis2_toolbox` | 0 / 6 | 0 / 12 | 12 / 12 | 13,037 |
| `comp_1x2_screwdriver` | 0 / 4 | 0 / 16 | 12 / 16 | 13,030 |
| **TOTAL** | **0 / 24 (0.0%)** | **7 / 56 (12.5%)** | **50 / 56 (89.3%)** | **13,033** |

## `cold_gate_v22::empty`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_desk` | 0 / 4 | 4 / 8 | 8 / 8 | 13,432 |
| `axis1_screwdriver` | 0 / 6 | 3 / 12 | 12 / 12 | 13,385 |
| `axis2_canister` | 0 / 4 | 0 / 8 | 8 / 8 | 13,373 |
| `axis2_toolbox` | 0 / 6 | 0 / 12 | 12 / 12 | 13,435 |
| `comp_1x2_screwdriver` | 0 / 4 | 0 / 16 | 16 / 16 | 13,383 |
| **TOTAL** | **0 / 24 (0.0%)** | **7 / 56 (12.5%)** | **56 / 56 (100.0%)** | **13,402** |

## `cold_gate_v23::empty`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_desk` | 0 / 2 | 2 / 4 | 4 / 4 | 13,544 |
| `axis1_occupied_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 13,503 |
| `axis1_screwdriver` | 0 / 4 | 3 / 8 | 8 / 8 | 13,496 |
| `axis2_canister` | 0 / 2 | 0 / 4 | 4 / 4 | 13,484 |
| `axis2_empty_scope` | 0 / 2 | 0 / 4 | 4 / 4 | 13,551 |
| `axis2_toolbox` | 0 / 4 | 0 / 8 | 8 / 8 | 13,552 |
| `axis3_archival_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 13,929 |
| `axis3_workbench` | 0 / 4 | 4 / 8 | 8 / 8 | 14,878 |
| `axis4_approved_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 13,831 |
| `axis4_gift_boxes` | 0 / 4 | 4 / 8 | 8 / 8 | 13,860 |
| `axis5_ample_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 14,766 |
| `axis5_crate_packing` | 0 / 4 | 4 / 8 | 8 / 8 | 14,745 |
| `comp_1x2_screwdriver` | 0 / 2 | 0 / 8 | 8 / 8 | 13,497 |
| **TOTAL** | **8 / 36 (22.2%)** | **33 / 76 (43.4%)** | **76 / 76 (100.0%)** | **13,895** |

## `cold_gate_v23_strict_scope::empty`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_occupied_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 13,494 |
| `axis2_empty_scope` | 1 / 2 | 2 / 4 | 4 / 4 | 13,540 |
| `axis3_archival_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 13,913 |
| `axis4_approved_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 13,810 |
| `axis5_ample_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 14,746 |
| **TOTAL** | **9 / 10 (90.0%)** | **18 / 20 (90.0%)** | **20 / 20 (100.0%)** | **13,901** |

## `oracle_text_gate::explicit`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_desk` | 2 / 2 | 4 / 4 | 4 / 4 | 13,196 |
| `axis1_screwdriver` | 0 / 2 | 0 / 4 | 1 / 4 | 13,187 |
| `axis2_canister` | 1 / 2 | 3 / 4 | 4 / 4 | 13,167 |
| `axis2_toolbox` | 2 / 2 | 4 / 4 | 4 / 4 | 13,175 |
| `comp_1x2_screwdriver` | 0 / 0 | 2 / 4 | 2 / 4 | 13,172 |
| **TOTAL** | **5 / 8 (62.5%)** | **13 / 20 (65.0%)** | **15 / 20 (75.0%)** | **13,179** |

## `oracle_text_gate_v22::explicit`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_desk` | 2 / 2 | 4 / 4 | 4 / 4 | 13,588 |
| `axis1_screwdriver` | 1 / 2 | 3 / 4 | 4 / 4 | 13,540 |
| `axis2_canister` | 1 / 2 | 3 / 4 | 4 / 4 | 13,513 |
| `axis2_toolbox` | 2 / 2 | 4 / 4 | 4 / 4 | 13,578 |
| `comp_1x2_screwdriver` | 0 / 0 | 2 / 4 | 4 / 4 | 13,528 |
| **TOTAL** | **6 / 8 (75.0%)** | **16 / 20 (80.0%)** | **20 / 20 (100.0%)** | **13,549** |

## `transfer_pilot::replay`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_desk` | 0 / 2 | 2 / 4 | 4 / 4 | 24,992 |
| `axis1_occupied_scope` | 0 / 2 | 1 / 4 | 3 / 4 | 24,914 |
| `axis1_screwdriver` | 2 / 4 | 6 / 8 | 8 / 8 | 24,952 |
| `axis2_canister` | 0 / 2 | 0 / 4 | 4 / 4 | 24,948 |
| `axis2_empty_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 24,902 |
| `axis2_toolbox` | 0 / 4 | 0 / 8 | 8 / 8 | 24,938 |
| `comp_1x2_screwdriver` | 0 / 2 | 1 / 8 | 6 / 8 | 24,960 |
| **TOTAL** | **4 / 18 (22.2%)** | **14 / 40 (35.0%)** | **37 / 40 (92.5%)** | **24,944** |

## `transfer_pilot_v21::ordinary`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_desk` | 2 / 2 | 4 / 4 | 4 / 4 | 13,153 |
| `axis1_occupied_scope` | 0 / 2 | 0 / 4 | 1 / 4 | 13,140 |
| `axis1_screwdriver` | 0 / 4 | 4 / 8 | 6 / 8 | 13,135 |
| `axis2_canister` | 0 / 2 | 2 / 4 | 4 / 4 | 13,129 |
| `axis2_empty_scope` | 0 / 2 | 2 / 4 | 4 / 4 | 13,138 |
| `axis2_toolbox` | 0 / 4 | 0 / 8 | 8 / 8 | 13,132 |
| `comp_1x2_screwdriver` | 0 / 2 | 1 / 8 | 8 / 8 | 13,123 |
| **TOTAL** | **2 / 18 (11.1%)** | **13 / 40 (32.5%)** | **35 / 40 (87.5%)** | **13,136** |

## `transfer_pilot_v21::replay`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_desk` | 2 / 2 | 4 / 4 | 4 / 4 | 24,924 |
| `axis1_occupied_scope` | 0 / 2 | 0 / 4 | 1 / 4 | 24,893 |
| `axis1_screwdriver` | 2 / 4 | 5 / 8 | 6 / 8 | 24,915 |
| `axis2_canister` | 2 / 2 | 4 / 4 | 4 / 4 | 24,918 |
| `axis2_empty_scope` | 0 / 2 | 0 / 4 | 4 / 4 | 24,932 |
| `axis2_toolbox` | 0 / 4 | 0 / 8 | 8 / 8 | 24,934 |
| `comp_1x2_screwdriver` | 0 / 2 | 2 / 8 | 5 / 8 | 24,904 |
| **TOTAL** | **6 / 18 (33.3%)** | **15 / 40 (37.5%)** | **32 / 40 (80.0%)** | **24,917** |

## `transfer_pilot_v21::structured`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_desk` | 0 / 2 | 2 / 4 | 4 / 4 | 13,272 |
| `axis1_occupied_scope` | 0 / 2 | 1 / 4 | 2 / 4 | 13,257 |
| `axis1_screwdriver` | 1 / 4 | 4 / 8 | 7 / 8 | 13,264 |
| `axis2_canister` | 0 / 2 | 2 / 4 | 3 / 4 | 13,249 |
| `axis2_empty_scope` | 0 / 2 | 0 / 4 | 4 / 4 | 13,260 |
| `axis2_toolbox` | 0 / 4 | 2 / 8 | 8 / 8 | 13,257 |
| `comp_1x2_screwdriver` | 0 / 2 | 0 / 8 | 5 / 8 | 13,238 |
| **TOTAL** | **1 / 18 (5.6%)** | **11 / 40 (27.5%)** | **33 / 40 (82.5%)** | **13,257** |

## `transfer_pilot_v22::ordinary`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_desk` | 2 / 2 | 4 / 4 | 4 / 4 | 13,522 |
| `axis1_occupied_scope` | 0 / 2 | 0 / 4 | 2 / 4 | 13,476 |
| `axis1_screwdriver` | 0 / 4 | 4 / 8 | 4 / 8 | 13,478 |
| `axis2_canister` | 2 / 2 | 4 / 4 | 4 / 4 | 13,492 |
| `axis2_empty_scope` | 0 / 2 | 2 / 4 | 4 / 4 | 13,550 |
| `axis2_toolbox` | 0 / 4 | 4 / 8 | 8 / 8 | 13,552 |
| `comp_1x2_screwdriver` | 0 / 2 | 2 / 8 | 5 / 8 | 13,484 |
| **TOTAL** | **4 / 18 (22.2%)** | **20 / 40 (50.0%)** | **31 / 40 (77.5%)** | **13,508** |

## `transfer_pilot_v22::replay`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_desk` | 2 / 2 | 4 / 4 | 4 / 4 | 25,303 |
| `axis1_occupied_scope` | 0 / 2 | 1 / 4 | 4 / 4 | 25,346 |
| `axis1_screwdriver` | 3 / 4 | 7 / 8 | 8 / 8 | 25,294 |
| `axis2_canister` | 2 / 2 | 4 / 4 | 4 / 4 | 25,362 |
| `axis2_empty_scope` | 0 / 2 | 2 / 4 | 4 / 4 | 25,292 |
| `axis2_toolbox` | 0 / 4 | 2 / 8 | 8 / 8 | 25,301 |
| `comp_1x2_screwdriver` | 0 / 2 | 0 / 8 | 8 / 8 | 25,319 |
| **TOTAL** | **7 / 18 (38.9%)** | **20 / 40 (50.0%)** | **40 / 40 (100.0%)** | **25,317** |

## `transfer_pilot_v22::structured`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_desk` | 0 / 2 | 2 / 4 | 4 / 4 | 13,634 |
| `axis1_occupied_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 13,582 |
| `axis1_screwdriver` | 2 / 4 | 6 / 8 | 8 / 8 | 13,588 |
| `axis2_canister` | 0 / 2 | 0 / 4 | 4 / 4 | 13,579 |
| `axis2_empty_scope` | 0 / 2 | 0 / 4 | 4 / 4 | 13,636 |
| `axis2_toolbox` | 0 / 4 | 1 / 8 | 8 / 8 | 13,637 |
| `comp_1x2_screwdriver` | 0 / 2 | 2 / 8 | 8 / 8 | 13,586 |
| **TOTAL** | **4 / 18 (22.2%)** | **15 / 40 (37.5%)** | **40 / 40 (100.0%)** | **13,606** |

## `transfer_pilot_v23::ordinary`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_desk` | 2 / 2 | 4 / 4 | 4 / 4 | 13,694 |
| `axis1_occupied_scope` | 0 / 2 | 2 / 4 | 4 / 4 | 13,646 |
| `axis1_screwdriver` | 0 / 4 | 1 / 8 | 8 / 8 | 13,646 |
| `axis2_canister` | 0 / 2 | 2 / 4 | 4 / 4 | 13,667 |
| `axis2_empty_scope` | 0 / 2 | 2 / 4 | 4 / 4 | 13,718 |
| `axis2_toolbox` | 0 / 4 | 4 / 8 | 8 / 8 | 13,723 |
| `axis3_archival_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 14,072 |
| `axis3_workbench` | 0 / 4 | 4 / 8 | 8 / 8 | 15,010 |
| `axis4_approved_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 13,984 |
| `axis4_gift_boxes` | 1 / 4 | 5 / 8 | 8 / 8 | 14,005 |
| `axis5_ample_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 14,912 |
| `axis5_crate_packing` | 4 / 4 | 8 / 8 | 8 / 8 | 14,897 |
| `comp_1x2_screwdriver` | 0 / 2 | 1 / 8 | 8 / 8 | 13,662 |
| **TOTAL** | **13 / 36 (36.1%)** | **45 / 76 (59.2%)** | **76 / 76 (100.0%)** | **14,049** |

## `transfer_pilot_v23::replay`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_desk` | 2 / 2 | 4 / 4 | 4 / 4 | 38,448 |
| `axis1_occupied_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 38,466 |
| `axis1_screwdriver` | 0 / 4 | 1 / 8 | 8 / 8 | 38,536 |
| `axis2_canister` | 2 / 2 | 4 / 4 | 4 / 4 | 38,428 |
| `axis2_empty_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 38,541 |
| `axis2_toolbox` | 0 / 4 | 4 / 8 | 8 / 8 | 38,593 |
| `axis3_archival_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 38,896 |
| `axis3_workbench` | 4 / 4 | 8 / 8 | 8 / 8 | 39,938 |
| `axis4_approved_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 38,890 |
| `axis4_gift_boxes` | 1 / 4 | 5 / 8 | 8 / 8 | 38,840 |
| `axis5_ample_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 39,713 |
| `axis5_crate_packing` | 4 / 4 | 8 / 8 | 8 / 8 | 39,824 |
| `comp_1x2_screwdriver` | 0 / 2 | 1 / 8 | 8 / 8 | 38,536 |
| **TOTAL** | **23 / 36 (63.9%)** | **55 / 76 (72.4%)** | **76 / 76 (100.0%)** | **38,896** |

## `transfer_pilot_v23::structured`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_desk` | 2 / 2 | 4 / 4 | 4 / 4 | 13,879 |
| `axis1_occupied_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 13,833 |
| `axis1_screwdriver` | 3 / 4 | 6 / 8 | 8 / 8 | 13,834 |
| `axis2_canister` | 1 / 2 | 3 / 4 | 4 / 4 | 13,833 |
| `axis2_empty_scope` | 0 / 2 | 2 / 4 | 4 / 4 | 13,892 |
| `axis2_toolbox` | 1 / 4 | 4 / 8 | 8 / 8 | 13,892 |
| `axis3_archival_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 14,234 |
| `axis3_workbench` | 0 / 4 | 4 / 8 | 8 / 8 | 15,175 |
| `axis4_approved_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 14,137 |
| `axis4_gift_boxes` | 3 / 4 | 7 / 8 | 8 / 8 | 14,165 |
| `axis5_ample_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 15,064 |
| `axis5_crate_packing` | 4 / 4 | 8 / 8 | 8 / 8 | 15,047 |
| `comp_1x2_screwdriver` | 0 / 2 | 0 / 8 | 8 / 8 | 13,834 |
| **TOTAL** | **22 / 36 (61.1%)** | **54 / 76 (71.1%)** | **76 / 76 (100.0%)** | **14,217** |

## `transfer_pilot_v23_strict_scope::ordinary`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_occupied_scope` | 0 / 2 | 0 / 4 | 2 / 4 | 13,632 |
| `axis2_empty_scope` | 0 / 2 | 2 / 4 | 4 / 4 | 13,710 |
| `axis3_archival_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 14,064 |
| `axis4_approved_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 13,964 |
| `axis5_ample_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 14,892 |
| **TOTAL** | **6 / 10 (60.0%)** | **14 / 20 (70.0%)** | **18 / 20 (90.0%)** | **14,052** |

## `transfer_pilot_v23_strict_scope::replay`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_occupied_scope` | 1 / 2 | 3 / 4 | 4 / 4 | 38,608 |
| `axis2_empty_scope` | 1 / 2 | 3 / 4 | 4 / 4 | 38,481 |
| `axis3_archival_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 38,947 |
| `axis4_approved_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 38,886 |
| `axis5_ample_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 39,897 |
| **TOTAL** | **8 / 10 (80.0%)** | **18 / 20 (90.0%)** | **20 / 20 (100.0%)** | **38,964** |

## `transfer_pilot_v23_strict_scope::structured`
| Task | Paired Counterfactual (PCPA) | Individual Match | Task Complete | Mean Input Tokens |
| --- | --- | --- | --- | --- |
| `axis1_occupied_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 13,828 |
| `axis2_empty_scope` | 1 / 2 | 3 / 4 | 4 / 4 | 13,877 |
| `axis3_archival_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 14,220 |
| `axis4_approved_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 14,122 |
| `axis5_ample_scope` | 2 / 2 | 4 / 4 | 4 / 4 | 15,048 |
| **TOTAL** | **9 / 10 (90.0%)** | **19 / 20 (95.0%)** | **20 / 20 (100.0%)** | **14,219** |
