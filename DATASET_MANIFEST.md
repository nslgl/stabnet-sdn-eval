# Dataset manifest

## SD-VANET

| File | Bytes | SHA-256 |
|---|---|---|
| datasets/ealgul/mobilesdnnet/MobileSDNnet.xlsx | 3030811 | `e30c0eb806d4ec8be1346c0becdbf1691fcb95cb1f364359b0394e49e8010a54` |

Records after selection: 17759; features: 21; classes: {'Normal': 6806, 'TCP': 3739, 'UDP': 3617, 'ICMP': 3597}
Selection: {'time_col': None, 'target': 'target'}
Removed columns: ifindex, of_dpid, ifname, ifdirection, ifoperstatus, ifadminstatus, iftype, of_port, ifspeed

## SD-SCADA

| File | Bytes | SHA-256 |
|---|---|---|
| datasets/ealgul/sdn-scadanet/SDN_SCADAnet.xlsx | 1084436 | `3d5b954fd3cad69cd64d7e9f1be50706a7d7cac6fa9ba393e0e95967058ae8d5` |

Records after selection: 5652; features: 50; classes: {'UDP': 1584, 'TCP': 1476, 'Normal': 1404, 'ICMP': 1188}
Selection: {'time_col': None, 'target': 'class'}
Removed columns: Unnamed: 0, analyzer_agent_count, analyzer_cpu_available_cores, analyzer_cpu_load_process, analyzer_cpu_load_system, analyzer_cpu_time_ms, analyzer_discarded_datagrams, analyzer_gc_count, analyzer_gc_time_ms, analyzer_heap_max_bytes, analyzer_heap_used_bytes, analyzer_http_connections_current, analyzer_http_connections_total, analyzer_http_received_bytes, analyzer_http_received_messages, analyzer_http_sent_bytes, analyzer_http_sent_messages, analyzer_mem_free_bytes, analyzer_mem_total_bytes, analyzer_parse_errors, analyzer_received_bytes, analyzer_received_datagrams, analyzer_unsupported_version_datagrams, analyzer_uptime_ms, ifspeed

## InSDN

| File | Bytes | SHA-256 |
|---|---|---|
| datasets/mohdadilz/insdn-dataset/InSDN_DatasetCSV/Normal_data.csv | 33608939 | `75c5ea5e3526c9500e3d73cbdb11b99ff3fbfb8dac8dff8c39e9dd35d60556b3` |
| datasets/mohdadilz/insdn-dataset/InSDN_DatasetCSV/OVS.csv | 55312637 | `8b218c16769dea961028d511928e7da139302afe341cea29dd65e526d580e092` |
| datasets/mohdadilz/insdn-dataset/InSDN_DatasetCSV/metasploitable-2.csv | 52789315 | `5cc80c7b5707bf92d3ea501a9af8b488cc4680f0a5b29b5b608e92bbe6e297a7` |

Records after selection: 44118; features: 65; classes: {'Normal': 11404, 'DDoS': 11086, 'Probe': 10904, 'DoS': 10724}
Selection: {'keep_classes': ['Normal', 'DoS', 'DDoS', 'Probe'], 'max_rows_per_class': 12000, 'time_col': 'Timestamp', 'target': 'Label'}
Removed columns: Flow ID, Src IP, Src Port, Dst IP, Dst Port, Timestamp

## SDN-MV

| File | Bytes | SHA-256 |
|---|---|---|
| datasets/ealgul/sdn-mv-entropy/Multi-Vector Distributed DDoS Dataset with Sliding/individual_clean_csv/train_clean_csv/train_icmp_clean.csv | 5727046 | `d66f4f11ba16f8c3edea0a2133c5ec29340425a547da266aa2218b0b49e89130` |
| datasets/ealgul/sdn-mv-entropy/Multi-Vector Distributed DDoS Dataset with Sliding/individual_clean_csv/train_clean_csv/train_lowrate_clean.csv | 3881577 | `dba9ecd543720ecd0fd57d53560f6676653b0837cd91ac695a68f5e643e8550d` |
| datasets/ealgul/sdn-mv-entropy/Multi-Vector Distributed DDoS Dataset with Sliding/individual_clean_csv/train_clean_csv/train_syn_clean.csv | 6294633 | `3b7a4e7f5dbcd41685bb0193869621176e880ab5ed1bbf1ae38f5106b5ca5277` |
| datasets/ealgul/sdn-mv-entropy/Multi-Vector Distributed DDoS Dataset with Sliding/individual_clean_csv/train_clean_csv/train_udp_clean.csv | 5908870 | `9fb13e50d69395d530a617f0ce8703dadb8c5af7ba4a517459eae900b1bd6bd5` |
| datasets/ealgul/sdn-mv-entropy/Multi-Vector Distributed DDoS Dataset with Sliding/individual_clean_csv/test_clean_csv/test_icmp_clean.csv | 3056727 | `281213ca2948d4d0b4532368ee7a4a3147dc4c13a0a7c4ff43614184cfa44ed9` |
| datasets/ealgul/sdn-mv-entropy/Multi-Vector Distributed DDoS Dataset with Sliding/individual_clean_csv/test_clean_csv/test_lowrate_clean.csv | 2574707 | `66592ab95525e899c7c7b47dbfc8a86af621803ebde7f63b054743bbca58b754` |
| datasets/ealgul/sdn-mv-entropy/Multi-Vector Distributed DDoS Dataset with Sliding/individual_clean_csv/test_clean_csv/test_syn_clean.csv | 4155602 | `5a5fcdf800e4820a1e859bdebbc646dad8df27ff74a11fcda2790d04dfae042a` |
| datasets/ealgul/sdn-mv-entropy/Multi-Vector Distributed DDoS Dataset with Sliding/individual_clean_csv/test_clean_csv/test_udp_clean.csv | 3202143 | `7cb2cd65b5b498a1c84e728a3914c2f70dda86c8ebcd832ce250090673346e8c` |

Records after selection: 42933; features: 72; classes: {'Normal': 13927, 'SYN': 9870, 'ICMP': 7959, 'UDP': 7457, 'SYN-LowRate': 3720}
Selection: {'time_col': 'Timestamp', 'target': 'Label'}
Removed columns: Flow ID, Src IP, Src Port, Dst IP, Dst Port, Protocol_Name, Timestamp, Binary_Label
