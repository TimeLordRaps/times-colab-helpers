"""Exact source allowlist and explicit versioned grading-correction provenance.

The inherited campaign ID is a continuity key, not a claim that new grading
observations were produced by the old implementation. Immutable old grade
validation and a separate registered amendment retain both histories.
"""
import copy
import hashlib
from pathlib import Path
LEGACY_BASELINE = {'v41_auth.py': '09886f810dcb21b87acffa3de6b3fafc0343b75714a38f1f0509d79bd2541342',
 'v4_generation.py': '192c89f1412a1bae7380fc23a97d6edf1bad72cc77363e6234e92ca1261d7e0a',
 'v4_render_judge.py': 'c0604a65062e1386f9d1bf05de1eed6f307710fcf9f778b9fa40a96ed8c1ee06',
 'v4_training.py': 'b5baff4296521e5307b509fc5ffa820313c0fb89f30f49b2d40b72c27f9ef0d8',
 'v5_campaign.py': '0daebc8e6362a5eeb03fb385edf89bbca51ee41965364b00a1a72a4332046993',
 'v5_checkpoint_retention.py': '5486296ff20e42d2e4b7befdf5a74e0e270f07608ae76aaa8db65b7d16020fe3',
 'v5_config.py': '8debc90b28cfa17e744dac470b5e1af2c27a785f49b2d0a0e23e551a9b7d6f38',
 'v5_data.py': '42314d18bcf990713027dbc8cb23fd2cfbdcfa9959d000ede0b13e2ac881844a',
 'v5_dataset_release.py': '1abdc9235d763f7d18c6a87a7d774fc028468a5b0ff8736fd0a97434384ca2c1',
 'v5_durable_training.py': '280c5d546719375981da6442493c248a9d68583fa4da17ac698c2ae600b87f77',
 'v5_export.py': '1d02a2a542faa612eeab3bcc74b3611cc038e0478b1e3cb15e96c27e390cb959',
 'v5_generation.py': '2068abae1658f509814aeee7afccaeab47d62c6b75fbf17e0056aaf8255e6b53',
 'v5_gradient_evaluation.py': 'f9694b75b16e00ec42964692ae3a8f194d1788c2950f2a56b91735ab20751926',
 'v5_gradient_protocol.py': '6da041606bfb59402227f7fae6851f451d6286b4dc45aafd3a1bcd1a6937b308',
 'v5_gradient_student.py': 'dfbddf9037df52c58fb6a84e791f7985cb0992c3d0e362ce8263e3e77ff1613a',
 'v5_gradient_study.py': '75252429b52f348f1de327bbc8793e521215a7c6e84010d7fc608f428c38440c',
 'v5_hub.py': 'dee0e4ff659dae3edc50c8d09e6a241e07fe475e8c065b3d0b3d61231f3cd722',
 'v5_hub_transport.py': '0ccaf0916e8b83871341f64c1e3e4204f2b690b7b9f1f71f7d740d47997aeed2',
 'v5_incremental_storage.py': 'aa38b9c4c54ff82744af6918438d96af2070af24d4b8423af60022b832bbe50a',
 'v5_judge.py': '92ec988086cfea116ba93e52a5b06d4020020607caae2744f39d47bad3d93171',
 'v5_model_card.py': 'e82e66b973a0a793357e155446ecf8cf87c0c02cdf2cabf71c9260b83a8a88a4',
 'v5_native_kernels.py': '11b9c8c25c8dc532aec88a4a2fbf34d3bf4f83bd3dd9d40f090f4f783c5bd50e',
 'v5_notebook_support.py': '091a0b81c3f55d72388ab8d33314f0d837e4b9e8ac9b4e96ed5d5eba59649692',
 'v5_recovery.py': 'c9176955aae69056f53aab9301bd5e7e36c37e832ac851b0434e826fe7cc2436',
 'v5_reference_autotune.py': 'a1a6ad2cfaabfcc25aca04017e1bbcf3d2038a8a4d181b0bf1ef69b8124563f6',
 'v5_reference_batch.py': '7149b01e434ffdb1b2f578c44d0593464e9bdf816b98cce82033fca0373c6457',
 'v5_reference_pipeline.py': '8420c628acd489e98be42edb5818a7bb2602103a480579f9eee129ea1595a3ce',
 'v5_release_generation.py': '542f98b2052c214ef6e050c095f4ed1d47b2709542c34db2fd0b55ffebc9f010',
 'v5_renderer.py': 'afebd56620aa004ddb76112c153816708dc86e62a7ee8811500e2e880c7fb0d3',
 'v5_resume_cache.py': '31f3064ad57bed44c47d8d576f6d3c893be8cade9e49c5c30fb5541301562afe',
 'v5_resume_export.py': '5550c114d7a69b89ee7ed6af7a35f34d3ec1be6655ddaea964f98c3bc8041b23',
 'v5_resume_guard.py': 'fa4f25aa5751b78bdf52d4dd4f8e1de839b57a6611ec8764f8593df166e7a549',
 'v5_runtime_assets.py': '50337082af78d346aa6cb020a5f3e0feec9d066ab96a072440a92dd4ac174ee3',
 'v5_selective_access.py': '85d67cb63064e0c22084c71f5021c563b6fc723e271488c64e1817adcd1a2997',
 'v5_selective_identity.py': 'fc72b801db26d926fec79cd0643669ad9ce13315cd2c1e579b3c9037b6f2101e',
 'v5_selective_restore.py': 'ea27f90eccc0447212ca8aa07c8ddd4a70b3c0bafa24b53c5c4636730ade3abb',
 'v5_stage_benchmark.py': 'db5730bdb2995cf89a76c956c2389ab15c31a20bef61e597386b95fc771a68bb',
 'v5_stage_training.py': 'b6594528c3cf0a920951c20543ff8c1f0aa23d728b4fa1ddcb5f6f81d51305bd',
 'v5_stage_workflow.py': 'ac266d88a47f20a898ad5f1b7217d8dcd5f7cd3d4b89eec77a9806ea29447415',
 'v5_storage.py': '4dc6643247deca8aeac33a60e1ff84b1a3a16829feae26b3c4973200db234bb6',
 'v5_storage_compaction.py': '4084b034ffb9bfce55862da89a5be4c0e458d50a26b79b52e5274213e5303557',
 'v5_student.py': '59de4bea99650c664abf99ff69a3585162ee6182c76a9060f5792c95b83dc446',
 'v5_telemetry.py': 'fe9cf98e3f387a82c50b9bddd9804dbef269147439791c3147aa1f71367f3ebb'}

REGISTERED_SOURCES = {'v41_auth.py': '09886f810dcb21b87acffa3de6b3fafc0343b75714a38f1f0509d79bd2541342',
 'v4_generation.py': '192c89f1412a1bae7380fc23a97d6edf1bad72cc77363e6234e92ca1261d7e0a',
 'v4_render_judge.py': 'c0604a65062e1386f9d1bf05de1eed6f307710fcf9f778b9fa40a96ed8c1ee06',
 'v4_training.py': 'b5baff4296521e5307b509fc5ffa820313c0fb89f30f49b2d40b72c27f9ef0d8',
 'v5_campaign.py': '0daebc8e6362a5eeb03fb385edf89bbca51ee41965364b00a1a72a4332046993',
 'v5_checkpoint_retention.py': '5486296ff20e42d2e4b7befdf5a74e0e270f07608ae76aaa8db65b7d16020fe3',
 'v5_config.py': '8debc90b28cfa17e744dac470b5e1af2c27a785f49b2d0a0e23e551a9b7d6f38',
 'v5_data.py': '42314d18bcf990713027dbc8cb23fd2cfbdcfa9959d000ede0b13e2ac881844a',
 'v5_dataset_release.py': '1abdc9235d763f7d18c6a87a7d774fc028468a5b0ff8736fd0a97434384ca2c1',
 'v5_durable_training.py': '280c5d546719375981da6442493c248a9d68583fa4da17ac698c2ae600b87f77',
 'v5_export.py': '1d02a2a542faa612eeab3bcc74b3611cc038e0478b1e3cb15e96c27e390cb959',
 'v5_generation.py': '2068abae1658f509814aeee7afccaeab47d62c6b75fbf17e0056aaf8255e6b53',
 'v5_gradient_evaluation.py': 'c8c58ad6847f6d1c55148badbf989d5fe619fdc2513f29459d785ad64756983f',
 'v5_gradient_protocol.py': '6da041606bfb59402227f7fae6851f451d6286b4dc45aafd3a1bcd1a6937b308',
 'v5_gradient_student.py': 'dfbddf9037df52c58fb6a84e791f7985cb0992c3d0e362ce8263e3e77ff1613a',
 'v5_gradient_study.py': '75252429b52f348f1de327bbc8793e521215a7c6e84010d7fc608f428c38440c',
 'v5_hub.py': 'dee0e4ff659dae3edc50c8d09e6a241e07fe475e8c065b3d0b3d61231f3cd722',
 'v5_hub_transport.py': '0ccaf0916e8b83871341f64c1e3e4204f2b690b7b9f1f71f7d740d47997aeed2',
 'v5_incremental_storage.py': 'aa38b9c4c54ff82744af6918438d96af2070af24d4b8423af60022b832bbe50a',
 'v5_judge.py': '7c9b55158301e0f72e1e4cccc3511300edf6b31e2debac75f2d320822ad086bb',
 'v5_model_card.py': 'e82e66b973a0a793357e155446ecf8cf87c0c02cdf2cabf71c9260b83a8a88a4',
 'v5_native_kernels.py': '11b9c8c25c8dc532aec88a4a2fbf34d3bf4f83bd3dd9d40f090f4f783c5bd50e',
 'v5_notebook_support.py': '091a0b81c3f55d72388ab8d33314f0d837e4b9e8ac9b4e96ed5d5eba59649692',
 'v5_recovery.py': 'c9176955aae69056f53aab9301bd5e7e36c37e832ac851b0434e826fe7cc2436',
 'v5_reference_autotune.py': 'becc388f7a231348f8bf2779b9f43643809dba940ec10c2ab6172eaa3b7c5f82',
 'v5_reference_batch.py': '2e452880fed3eab2b9ca4e8fba0be3a65feee41821470b8bc4c4c01da564b28c',
 'v5_reference_pipeline.py': '8420c628acd489e98be42edb5818a7bb2602103a480579f9eee129ea1595a3ce',
 'v5_release_generation.py': '542f98b2052c214ef6e050c095f4ed1d47b2709542c34db2fd0b55ffebc9f010',
 'v5_renderer.py': 'afebd56620aa004ddb76112c153816708dc86e62a7ee8811500e2e880c7fb0d3',
 'v5_resume_cache.py': '31f3064ad57bed44c47d8d576f6d3c893be8cade9e49c5c30fb5541301562afe',
 'v5_resume_export.py': '5550c114d7a69b89ee7ed6af7a35f34d3ec1be6655ddaea964f98c3bc8041b23',
 'v5_resume_guard.py': 'fa4f25aa5751b78bdf52d4dd4f8e1de839b57a6611ec8764f8593df166e7a549',
 'v5_runtime_assets.py': '50337082af78d346aa6cb020a5f3e0feec9d066ab96a072440a92dd4ac174ee3',
 'v5_selective_access.py': '85d67cb63064e0c22084c71f5021c563b6fc723e271488c64e1817adcd1a2997',
 'v5_selective_identity.py': 'fc72b801db26d926fec79cd0643669ad9ce13315cd2c1e579b3c9037b6f2101e',
 'v5_selective_restore.py': 'ea27f90eccc0447212ca8aa07c8ddd4a70b3c0bafa24b53c5c4636730ade3abb',
 'v5_stage_benchmark.py': 'db5730bdb2995cf89a76c956c2389ab15c31a20bef61e597386b95fc771a68bb',
 'v5_stage_training.py': 'b6594528c3cf0a920951c20543ff8c1f0aa23d728b4fa1ddcb5f6f81d51305bd',
 'v5_stage_workflow.py': 'ac266d88a47f20a898ad5f1b7217d8dcd5f7cd3d4b89eec77a9806ea29447415',
 'v5_storage.py': '4dc6643247deca8aeac33a60e1ff84b1a3a16829feae26b3c4973200db234bb6',
 'v5_storage_compaction.py': '4084b034ffb9bfce55862da89a5be4c0e458d50a26b79b52e5274213e5303557',
 'v5_student.py': '6439583b7a9637b2eaa950f45a71fd97e4e6dd176bd5daa41a2ea277f33c0bc3',
 'v5_telemetry.py': 'fe9cf98e3f387a82c50b9bddd9804dbef269147439791c3147aa1f71367f3ebb',
 'v6_benchmark_suite.py': '108b78384ec86ef330c817954f642724b1e88ff1bc818473ef7b989907830fe0',
 'v6_checkpoint_io.py': '6c878fd4023e5dc4e08ca06483d7a097aa7810bfcd2d0b300594a18a3ede6d59',
 'v6_checkpoint_retention.py': '9bfdd2886db1a3694df7e310181b27557c67469666c19d967d5a6b7656a2a8eb',
 'v6_curation.py': '969f2016d2d123d0b13ecbf8b93640574cf42e37cfcd5912c194d783ddf60477',
 'v6_durable_store.py': '6f27c842a5d5fbd19b71bf4c023e1e883be4b70f1b389a78c9dc722ce663411a',
 'v6_full_training.py': 'e05daa90a9e107c809dcd3a39f1f2cb17ffcf1fa46f8ad4593420e56db86d71a',
 'v6_gradient_evaluation.py': '4e85078513a6b939934b0de786baafada57563c4a5986e4fe522a871989d90f2',
 'v6_gradient_protocol.py': '2c733ad5d2ab9271e51676e94e435e13e49575e244be6bf1328e3d1f848c0149',
 'v6_gradient_study.py': '5054de77c9d938360827dbac1102e5682a2eefde40fbb2abf4c3d6e181d2e52b',
 'v6_grading.py': '7620694e73973658fa8e082fb6d5eb572dc7b88f8747368309a671b89f0ea72e',
 'v6_grading_parent.py': '234efa3fc4aaca8cfa14055e24e9282ede33f2ebbb0ec9b8983da28cb1f39713',
 'v6_javascript_support.py': 'ac8c64f74353c929d38c6c316fe68607b4a652c3977abe10558e17c5ed88951d',
 'v6_native_smoke.py': '990cd306a20331c97672742354aa6b35d1e7314126f6fa678cf961d9bb0e1b66',
 'v6_publish.py': '5781408f30f44983399d2b3ce77454c7d16e297635195e07be385fb9383a7b7b',
 'v6_release_cards.py': '2da52b8ff422a7644089d265c4c5f0b9f40a03515c4bdb83e7347d8f48e5d893',
 'v6_runall_controller.py': '1ba4f647e9997822ec907458dbf121ea9ce2e2b66f9c2f95fe28a66a5a2bb241',
 'v6_storage_account.py': '87aa4bfaec0d4cc0787abeb48eb854fa25cd12b4aecd9b3bee5cf6d94c3db2ec',
 'v6_worker.py': 'ede048574855f6df059072089129269d46ebde186ae5956e69deaaf364a75a5b',
 'v6_workflow.py': '730568c7d936d0d329215a870d73087e5e8250cec46164432f6b74474e4be91a'}

ALLOWED_EXECUTION_SOURCES = {'v41_auth.py': '32eb232b71b0ade6c98f94a9a7ebe4eb9a2b94930f609c48813f276556e2af7c',
 'v4_generation.py': '192c89f1412a1bae7380fc23a97d6edf1bad72cc77363e6234e92ca1261d7e0a',
 'v4_render_judge.py': 'c0604a65062e1386f9d1bf05de1eed6f307710fcf9f778b9fa40a96ed8c1ee06',
 'v4_training.py': 'b5baff4296521e5307b509fc5ffa820313c0fb89f30f49b2d40b72c27f9ef0d8',
 'v5_campaign.py': '0daebc8e6362a5eeb03fb385edf89bbca51ee41965364b00a1a72a4332046993',
 'v5_checkpoint_retention.py': '5486296ff20e42d2e4b7befdf5a74e0e270f07608ae76aaa8db65b7d16020fe3',
 'v5_config.py': '8debc90b28cfa17e744dac470b5e1af2c27a785f49b2d0a0e23e551a9b7d6f38',
 'v5_data.py': '42314d18bcf990713027dbc8cb23fd2cfbdcfa9959d000ede0b13e2ac881844a',
 'v5_dataset_release.py': '1abdc9235d763f7d18c6a87a7d774fc028468a5b0ff8736fd0a97434384ca2c1',
 'v5_durable_training.py': '280c5d546719375981da6442493c248a9d68583fa4da17ac698c2ae600b87f77',
 'v5_export.py': '608e0eac576188f3673883fb90255218e45486a8142605be5e8a8a159abdacd4',
 'v5_generation.py': '2068abae1658f509814aeee7afccaeab47d62c6b75fbf17e0056aaf8255e6b53',
 'v5_gradient_evaluation.py': '4b08736972ae0796d8bb2e942207b94189a4e27a406377f596669fdebaa48cbe',
 'v5_gradient_protocol.py': '6da041606bfb59402227f7fae6851f451d6286b4dc45aafd3a1bcd1a6937b308',
 'v5_gradient_student.py': 'dfbddf9037df52c58fb6a84e791f7985cb0992c3d0e362ce8263e3e77ff1613a',
 'v5_gradient_study.py': '75252429b52f348f1de327bbc8793e521215a7c6e84010d7fc608f428c38440c',
 'v5_hub.py': 'dee0e4ff659dae3edc50c8d09e6a241e07fe475e8c065b3d0b3d61231f3cd722',
 'v5_hub_transport.py': '0ccaf0916e8b83871341f64c1e3e4204f2b690b7b9f1f71f7d740d47997aeed2',
 'v5_incremental_storage.py': 'aa38b9c4c54ff82744af6918438d96af2070af24d4b8423af60022b832bbe50a',
 'v5_judge.py': '7c9b55158301e0f72e1e4cccc3511300edf6b31e2debac75f2d320822ad086bb',
 'v5_model_card.py': 'e82e66b973a0a793357e155446ecf8cf87c0c02cdf2cabf71c9260b83a8a88a4',
 'v5_native_kernels.py': '11b9c8c25c8dc532aec88a4a2fbf34d3bf4f83bd3dd9d40f090f4f783c5bd50e',
 'v5_notebook_support.py': '4aa468f5790264d96324e8c32de9b7f608106715a15f1e8f04897ae2189abd00',
 'v5_recovery.py': 'c9176955aae69056f53aab9301bd5e7e36c37e832ac851b0434e826fe7cc2436',
 'v5_reference_autotune.py': 'c10dd29ad9382f04d74188e17dbf28208f63332eedb007d585dca29a8d4e645d',
 'v5_reference_batch.py': '85f2bf353c20d8ef6540e9d66fe197bbdad2ced58cffbd0879a6881e8b336325',
 'v5_reference_pipeline.py': '8420c628acd489e98be42edb5818a7bb2602103a480579f9eee129ea1595a3ce',
 'v5_release_generation.py': '542f98b2052c214ef6e050c095f4ed1d47b2709542c34db2fd0b55ffebc9f010',
 'v5_renderer.py': 'afebd56620aa004ddb76112c153816708dc86e62a7ee8811500e2e880c7fb0d3',
 'v5_resume_cache.py': '31f3064ad57bed44c47d8d576f6d3c893be8cade9e49c5c30fb5541301562afe',
 'v5_resume_export.py': '5550c114d7a69b89ee7ed6af7a35f34d3ec1be6655ddaea964f98c3bc8041b23',
 'v5_resume_guard.py': 'fa4f25aa5751b78bdf52d4dd4f8e1de839b57a6611ec8764f8593df166e7a549',
 'v5_runtime_assets.py': '50337082af78d346aa6cb020a5f3e0feec9d066ab96a072440a92dd4ac174ee3',
 'v5_selective_access.py': '85d67cb63064e0c22084c71f5021c563b6fc723e271488c64e1817adcd1a2997',
 'v5_selective_identity.py': 'fc72b801db26d926fec79cd0643669ad9ce13315cd2c1e579b3c9037b6f2101e',
 'v5_selective_restore.py': 'ea27f90eccc0447212ca8aa07c8ddd4a70b3c0bafa24b53c5c4636730ade3abb',
 'v5_stage_benchmark.py': 'db5730bdb2995cf89a76c956c2389ab15c31a20bef61e597386b95fc771a68bb',
 'v5_stage_training.py': 'b6594528c3cf0a920951c20543ff8c1f0aa23d728b4fa1ddcb5f6f81d51305bd',
 'v5_stage_workflow.py': 'ac266d88a47f20a898ad5f1b7217d8dcd5f7cd3d4b89eec77a9806ea29447415',
 'v5_storage.py': '4dc6643247deca8aeac33a60e1ff84b1a3a16829feae26b3c4973200db234bb6',
 'v5_storage_compaction.py': '4084b034ffb9bfce55862da89a5be4c0e458d50a26b79b52e5274213e5303557',
 'v5_student.py': '6439583b7a9637b2eaa950f45a71fd97e4e6dd176bd5daa41a2ea277f33c0bc3',
 'v5_telemetry.py': 'fe9cf98e3f387a82c50b9bddd9804dbef269147439791c3147aa1f71367f3ebb',
 'v6_agent_harness_payload.py': '74c253acd1d78fe081c95f291a3cbc3e218745500496ccaefbfa7d4c57dee355',
 'v6_benchmark_suite.py': '9841bc9c05ed6308fcde80958c560dfc0347c516023511336c6ad882edca9068',
 'v6_capacity_search.py': 'cc622a15691cf402cc00346e7b5eaff70923e3799e7dbeb2d55980ef0727861b',
 'v6_checkpoint_io.py': '6c878fd4023e5dc4e08ca06483d7a097aa7810bfcd2d0b300594a18a3ede6d59',
 'v6_checkpoint_retention.py': '367bc315a2f3f7f1fb58ad6e934a480d9d34793cabb0b139bbc26c07b70efbc2',
 'v6_curation.py': 'b988e6a371d3f541e87f1db45c326428d350bd3c37014fa2bb309e9e1da6b5c1',
 'v6_drive_release.py': 'c6dd728cc73d8c99534bfa763eeff7f26ec69dcfd77c2e80bf7e89c89af1521a',
 'v6_drive_store.py': '946162867717b5e8c819f0913119fbc684592d82496bd76f8c960ba81068aa44',
 'v6_durable_store.py': '18d3bda90352aee263ae2279981bd1cceb72801bdc44d080cc3452e7aa178a30',
 'v6_evidence_packs.py': '69aa4b0b2d11cc46b797274a29295a1cad9bf694f1ecc9ea523d5547d06ed178',
 'v6_full_training.py': 'bc1e99cc53eddc4387836b634988abc41883cccf96b5a1873275206a3e4e3d61',
 'v6_gradient_evaluation.py': '0596584280789847ffa1878d51d1413bd75caee7a7c607d88525791c09b40dba',
 'v6_gradient_protocol.py': '3e04df40f5e63dd53e428c83a882d70b57137b83946bd5f17a9323e7955d1038',
 'v6_gradient_study.py': '9bbd0dad21bf547b4b1159f16827ef93130d3e60dba67e8496528d3da8f6a8a8',
 'v6_grading.py': 'f888d24e628b8e2a4476eed9e114aeda558d6cce4bc8c79632f84c173fe0e902',
 'v6_grading_legacy.py': '7620694e73973658fa8e082fb6d5eb572dc7b88f8747368309a671b89f0ea72e',
 'v6_grading_parent.py': '234efa3fc4aaca8cfa14055e24e9282ede33f2ebbb0ec9b8983da28cb1f39713',
 'v6_grading_v2.py': '885cb3b14ae464bab6c28e8dc786930dc14af042fe30589f79adc1a4c0426867',
 'v6_javascript_support.py': 'ac8c64f74353c929d38c6c316fe68607b4a652c3977abe10558e17c5ed88951d',
 'v6_judge_health.py': '42b8764de690a6dfac5a7b91e7f1c9de3bb551213374c5752e3a662dc8b53eb1',
 'v6_native_smoke.py': '990cd306a20331c97672742354aa6b35d1e7314126f6fa678cf961d9bb0e1b66',
 'v6_parallel_execution.py': '4da3a841ad196ba59bd46910ba0b536af0ca5259bb0bad28e66d603e2e9ddaf2',
 'v6_parallel_training.py': '7d0a696663cdef7014484e90e1ba96e4e3550dd0d08fb05bb9d8433d94e1a0ec',
 'v6_preprocessing.py': '5d14f31fb4ce13ad14c5cd7010cb93b1d47c08413737de4f073df5d2b52a2b4f',
 'v6_private_test_release.py': '10c338ab5d15f22ef27bfe4a4dd08d149b865841820b21d31b7c8d427bbb305d',
 'v6_publish.py': 'f2614115c598df6e941ab8a478e6feb52de9c30c4b10e430c8eba1d8b67e65e0',
 'v6_release_cards.py': '3630ca2c0a8745e5107a6ef5c33def03790250a5c695aba7da8cb9238ec253e2',
 'v6_runall_controller.py': '1ba4f647e9997822ec907458dbf121ea9ce2e2b66f9c2f95fe28a66a5a2bb241',
 'v6_source_access.py': 'd1b58995b7e7bef598a45730fa0aae8fa68639187be321c3f276424c809dcc5e',
 'v6_storage_access.py': '30b663e894695fce65ae8009a2d5ccf77567bb156b7e48eb6b100c0138089a52',
 'v6_storage_account.py': 'd1e9f65f5a73bdf46c1bf781160b441c7b0f1876cabc2ec0a6eaccea3fd2815e',
 'v6_storage_guard.py': '57276c08c6065f83079ecc86df1a0efc543f80f4ad47516badfa3b7104711ae2',
 'v6_topk.py': '883299547296f4f28df71718eacb6ee0cc59b00501eca529dbda3611a7babf87',
 'v6_training_memory.py': '3e69ee5f3c8592c3fbe1375ce33f0bf20f8eaebd0253c1e7650573865530d787',
 'v6_worker.py': '8f9e36a7ec792368d8d4c924dcd3dc97e63f47c67ea4e45a0ca1be9ef767b1c5',
 'v6_workflow.py': 'b610710cbad17a8f8291c2a40f80aa6a7285d29f5c3ad2f1027206fcb86ea663'}

def legacy_execution_sources(registered):
    if registered != LEGACY_BASELINE:
        raise RuntimeError('Legacy campaign source inventory changed.')
    return {name: ALLOWED_EXECUTION_SOURCES[name] for name in registered}


def identity_sources(actual):
    if set(actual) != set(ALLOWED_EXECUTION_SOURCES) | {'v6_execution_compat.py'}:
        raise RuntimeError('Execution module inventory differs from the audited amendment.')
    if any(actual[name] != value for name,value in ALLOWED_EXECUTION_SOURCES.items()):
        raise RuntimeError('Unregistered source bytes cannot adopt this campaign continuity key.')
    _verify_readable_consumer_transport()
    return copy.deepcopy(REGISTERED_SOURCES)


def _verify_readable_consumer_transport():
    """Verify the explicit source-representation amendment before continuation.

    The loader's Python bytes changed. Every consumer output byte and its
    original manifest remain fixed; no training or grading policy is changed.
    The original scientific identity registries above remain untouched.
    """
    from v6_agent_harness_payload import HARNESS_FILES, manifest_bytes, payload_bytes
    raw = manifest_bytes()
    expected = 'f3211eeeca6922c0a2c905b5dc7f010e07653154a182d3d7f301171265990dd0'
    if hashlib.sha256(raw).hexdigest() != expected or len(HARNESS_FILES) != 20:
        raise RuntimeError('Readable consumer transport changed its original output manifest.')
    for name in HARNESS_FILES:
        payload_bytes(name)
    return {
        'schema': 'rl43d-readable-consumer-transport-amendment.v1',
        'original_payload_module_sha256': '2426f57d83875b9b77ff9dc48a23e11b9be715b219e14b2cf5638c63122c9b51',
        'executed_payload_module_sha256': ALLOWED_EXECUTION_SOURCES['v6_agent_harness_payload.py'],
        'consumer_manifest_sha256': expected, 'consumer_files_verified': 20,
        'source_representation': 'ordinary_readable_utf8_sibling_files',
        'consumer_output_bytes_unchanged': True,
        'scientific_identity_registries_unchanged': True,
        'training_and_grading_policy_changed': False,
        'loader_python_bytes_changed': True,
    }


def registered_curation_source_sha256(path):
    path=Path(path)
    if path.name!='v6_curation.py' or hashlib.sha256(path.read_bytes()).hexdigest()!=ALLOWED_EXECUTION_SOURCES['v6_curation.py']:
        raise RuntimeError('Unregistered curation code; campaign continuation refused.')
    return REGISTERED_SOURCES['v6_curation.py']



def registered_training_source_sha256(path):
    """Exact reviewed execution amendment; not a claim of bitwise equivalence."""
    path = Path(path)
    if path.name != 'v6_full_training.py' or hashlib.sha256(path.read_bytes()).hexdigest() != ALLOWED_EXECUTION_SOURCES['v6_full_training.py']:
        raise RuntimeError('Unregistered full-training code; checkpoint continuation refused.')
    return REGISTERED_SOURCES['v6_full_training.py']


def execution_record(actual):
    from v6_grading import AMENDMENT
    from v6_judge_health import POLICY as JUDGE_HEALTH_POLICY
    from v6_parallel_execution import AMENDMENT as PARALLEL_EXECUTION_AMENDMENT
    registered=identity_sources(actual)
    return {'schema':'rl43d-v6.6.9-source-reference-and-capacity-amendment.v1',
        'scope':'Explicit versioned grading correction within the retained campaign, not scientific equivalence to old code.',
        'scientific_source_changes':True,'scientific_campaign_identity_preserved':True,
        'campaign_identity_is_continuity_key_for_amendment':True,
        'scientific_equivalence_to_prior_grading_claimed':False,
        'operational_resume_patch_only':False,'prior_campaign_preserved':True,
        'numeric_quality_policy_changed':False,'prior_valid_decisions_keep_original_validator':True,
        'prior_v664_unknown_routing_recovery_is_historical':True,'v669_old_outcomes_regraded':False,
        'active_health_protocol':'rl43d-evidence-referenced-grading.v3',
        'capacity_search':'same unique panel, measured stress deadlines, actual schema-retry cost',
        'grading_amendment':copy.deepcopy(AMENDMENT),
        'parallel_execution_amendment':copy.deepcopy(PARALLEL_EXECUTION_AMENDMENT),
        'judge_health_accounting_amendment':copy.deepcopy(JUDGE_HEALTH_POLICY),
        'capacity_probe_repair': {'revision':'V6.6.5-capacity-source-validation',
            'scope':'operational probe validation; grading implementation and thresholds unchanged',
            'source_forwarded_to_probe_validator':True,
            'completed_invalid_singleton_is_not_timebox_only':True,
            'probe_responses_remain_diagnostic_only':True,
            'live_capacity_measurement_and_controls_still_required':True},
        'deterministic_replay_commit_every':256,'fresh_render_judge_checkpointing_changed':True,'fresh_checkpoint_policy':'one atomic outcome commit per completed batch; exception flush retains pending renders',
        'registered_source_hashes':registered,'executed_source_hashes':copy.deepcopy(actual),
        'consumer_harness_transport_amendment':_verify_readable_consumer_transport(),
        'training_memory_amendment':{
            'revision':'V6.6.11', 'pre_optimizer_oom_recovery':True,
            'complete_context_and_token_objective_preserved':True,
            'lossless_cpu_activation_offload':True, 'gpu_live_validation':False,
            'bitwise_equivalence_claimed':False, 'ranked_identity_inventory_preserved':True},
        'storage_access_amendment':{
            'revision':'V6.6.12', 'protocol':'rl43d-storage-access-recovery.v1',
            'scope':'early read authorization and next-checkpoint planning only',
            'account_inventory_403_is_not_quota_exhaustion':True,
            'explicit_read_credential_or_existing_credential_recheck':True,
            'read_credential_never_replaces_write_credential':True,
            'no_permission_bypass':True, 'no_deletion_added':True,
            'no_billing_or_visibility_change':True,
            'complete_checkpoint_budget_guard_retained':True,
            'live_account_access_verified_here':False},
        'storage_execution_amendment':{
            'read_only_account_usage_required':True, 'entire_checkpoint_checked_before_first_payload':True,
            'checkpoint_clock':'successful_training_update_time_only', 'deletions_added':False},
        'changed_modules':sorted(k for k in actual if registered.get(k)!=actual[k])}


RANKED_BASELINE_SOURCES = {'v41_auth.py': '09886f810dcb21b87acffa3de6b3fafc0343b75714a38f1f0509d79bd2541342',
 'v4_generation.py': '192c89f1412a1bae7380fc23a97d6edf1bad72cc77363e6234e92ca1261d7e0a',
 'v4_render_judge.py': 'c0604a65062e1386f9d1bf05de1eed6f307710fcf9f778b9fa40a96ed8c1ee06',
 'v4_training.py': 'b5baff4296521e5307b509fc5ffa820313c0fb89f30f49b2d40b72c27f9ef0d8',
 'v5_campaign.py': '0daebc8e6362a5eeb03fb385edf89bbca51ee41965364b00a1a72a4332046993',
 'v5_checkpoint_retention.py': '5486296ff20e42d2e4b7befdf5a74e0e270f07608ae76aaa8db65b7d16020fe3',
 'v5_config.py': '8debc90b28cfa17e744dac470b5e1af2c27a785f49b2d0a0e23e551a9b7d6f38',
 'v5_data.py': '42314d18bcf990713027dbc8cb23fd2cfbdcfa9959d000ede0b13e2ac881844a',
 'v5_dataset_release.py': '1abdc9235d763f7d18c6a87a7d774fc028468a5b0ff8736fd0a97434384ca2c1',
 'v5_durable_training.py': '280c5d546719375981da6442493c248a9d68583fa4da17ac698c2ae600b87f77',
 'v5_export.py': '608e0eac576188f3673883fb90255218e45486a8142605be5e8a8a159abdacd4',
 'v5_generation.py': '2068abae1658f509814aeee7afccaeab47d62c6b75fbf17e0056aaf8255e6b53',
 'v5_gradient_evaluation.py': '4b08736972ae0796d8bb2e942207b94189a4e27a406377f596669fdebaa48cbe',
 'v5_gradient_protocol.py': '6da041606bfb59402227f7fae6851f451d6286b4dc45aafd3a1bcd1a6937b308',
 'v5_gradient_student.py': 'dfbddf9037df52c58fb6a84e791f7985cb0992c3d0e362ce8263e3e77ff1613a',
 'v5_gradient_study.py': '75252429b52f348f1de327bbc8793e521215a7c6e84010d7fc608f428c38440c',
 'v5_hub.py': 'dee0e4ff659dae3edc50c8d09e6a241e07fe475e8c065b3d0b3d61231f3cd722',
 'v5_hub_transport.py': '0ccaf0916e8b83871341f64c1e3e4204f2b690b7b9f1f71f7d740d47997aeed2',
 'v5_incremental_storage.py': 'aa38b9c4c54ff82744af6918438d96af2070af24d4b8423af60022b832bbe50a',
 'v5_judge.py': '7c9b55158301e0f72e1e4cccc3511300edf6b31e2debac75f2d320822ad086bb',
 'v5_model_card.py': 'e82e66b973a0a793357e155446ecf8cf87c0c02cdf2cabf71c9260b83a8a88a4',
 'v5_native_kernels.py': '11b9c8c25c8dc532aec88a4a2fbf34d3bf4f83bd3dd9d40f090f4f783c5bd50e',
 'v5_notebook_support.py': '4aa468f5790264d96324e8c32de9b7f608106715a15f1e8f04897ae2189abd00',
 'v5_recovery.py': 'c9176955aae69056f53aab9301bd5e7e36c37e832ac851b0434e826fe7cc2436',
 'v5_reference_autotune.py': 'c10dd29ad9382f04d74188e17dbf28208f63332eedb007d585dca29a8d4e645d',
 'v5_reference_batch.py': '85f2bf353c20d8ef6540e9d66fe197bbdad2ced58cffbd0879a6881e8b336325',
 'v5_reference_pipeline.py': '8420c628acd489e98be42edb5818a7bb2602103a480579f9eee129ea1595a3ce',
 'v5_release_generation.py': '542f98b2052c214ef6e050c095f4ed1d47b2709542c34db2fd0b55ffebc9f010',
 'v5_renderer.py': 'afebd56620aa004ddb76112c153816708dc86e62a7ee8811500e2e880c7fb0d3',
 'v5_resume_cache.py': '31f3064ad57bed44c47d8d576f6d3c893be8cade9e49c5c30fb5541301562afe',
 'v5_resume_export.py': '5550c114d7a69b89ee7ed6af7a35f34d3ec1be6655ddaea964f98c3bc8041b23',
 'v5_resume_guard.py': 'fa4f25aa5751b78bdf52d4dd4f8e1de839b57a6611ec8764f8593df166e7a549',
 'v5_runtime_assets.py': '50337082af78d346aa6cb020a5f3e0feec9d066ab96a072440a92dd4ac174ee3',
 'v5_selective_access.py': '85d67cb63064e0c22084c71f5021c563b6fc723e271488c64e1817adcd1a2997',
 'v5_selective_identity.py': 'fc72b801db26d926fec79cd0643669ad9ce13315cd2c1e579b3c9037b6f2101e',
 'v5_selective_restore.py': 'ea27f90eccc0447212ca8aa07c8ddd4a70b3c0bafa24b53c5c4636730ade3abb',
 'v5_stage_benchmark.py': 'db5730bdb2995cf89a76c956c2389ab15c31a20bef61e597386b95fc771a68bb',
 'v5_stage_training.py': 'b6594528c3cf0a920951c20543ff8c1f0aa23d728b4fa1ddcb5f6f81d51305bd',
 'v5_stage_workflow.py': 'ac266d88a47f20a898ad5f1b7217d8dcd5f7cd3d4b89eec77a9806ea29447415',
 'v5_storage.py': '4dc6643247deca8aeac33a60e1ff84b1a3a16829feae26b3c4973200db234bb6',
 'v5_storage_compaction.py': '4084b034ffb9bfce55862da89a5be4c0e458d50a26b79b52e5274213e5303557',
 'v5_student.py': '6439583b7a9637b2eaa950f45a71fd97e4e6dd176bd5daa41a2ea277f33c0bc3',
 'v5_telemetry.py': 'fe9cf98e3f387a82c50b9bddd9804dbef269147439791c3147aa1f71367f3ebb',
 'v6_benchmark_suite.py': '108b78384ec86ef330c817954f642724b1e88ff1bc818473ef7b989907830fe0',
 'v6_capacity_search.py': 'cc622a15691cf402cc00346e7b5eaff70923e3799e7dbeb2d55980ef0727861b',
 'v6_checkpoint_io.py': '6c878fd4023e5dc4e08ca06483d7a097aa7810bfcd2d0b300594a18a3ede6d59',
 'v6_checkpoint_retention.py': '9bfdd2886db1a3694df7e310181b27557c67469666c19d967d5a6b7656a2a8eb',
 'v6_curation.py': 'b988e6a371d3f541e87f1db45c326428d350bd3c37014fa2bb309e9e1da6b5c1',
 'v6_durable_store.py': '18d5a6e28c39b881e00389349c7b82f16f5df1d8e65883351276e0395d345a03',
 'v6_evidence_packs.py': '69aa4b0b2d11cc46b797274a29295a1cad9bf694f1ecc9ea523d5547d06ed178',
 'v6_execution_compat.py': '4460b01450fb7de56e56d1ec449be28dfb789342e19fb3428feefb82a2042c11',
 'v6_full_training.py': '33762e1196a03fa852aa176883fe130ae6a0c76ae9eff6a140a90af2043b700c',
 'v6_gradient_evaluation.py': '0596584280789847ffa1878d51d1413bd75caee7a7c607d88525791c09b40dba',
 'v6_gradient_protocol.py': '3e04df40f5e63dd53e428c83a882d70b57137b83946bd5f17a9323e7955d1038',
 'v6_gradient_study.py': '78586d532e3aac3aad0845901097645c656aeb0527a56dfcabded1ed482b72a4',
 'v6_grading.py': 'f888d24e628b8e2a4476eed9e114aeda558d6cce4bc8c79632f84c173fe0e902',
 'v6_grading_legacy.py': '7620694e73973658fa8e082fb6d5eb572dc7b88f8747368309a671b89f0ea72e',
 'v6_grading_parent.py': '234efa3fc4aaca8cfa14055e24e9282ede33f2ebbb0ec9b8983da28cb1f39713',
 'v6_grading_v2.py': '885cb3b14ae464bab6c28e8dc786930dc14af042fe30589f79adc1a4c0426867',
 'v6_javascript_support.py': 'ac8c64f74353c929d38c6c316fe68607b4a652c3977abe10558e17c5ed88951d',
 'v6_judge_health.py': '42b8764de690a6dfac5a7b91e7f1c9de3bb551213374c5752e3a662dc8b53eb1',
 'v6_native_smoke.py': '990cd306a20331c97672742354aa6b35d1e7314126f6fa678cf961d9bb0e1b66',
 'v6_parallel_execution.py': '4da3a841ad196ba59bd46910ba0b536af0ca5259bb0bad28e66d603e2e9ddaf2',
 'v6_parallel_training.py': '6f898f72f3ee3c658ebe01da304864724b9d15809f811fb0c8c4394de7a532d7',
 'v6_preprocessing.py': '5d14f31fb4ce13ad14c5cd7010cb93b1d47c08413737de4f073df5d2b52a2b4f',
 'v6_publish.py': '9a6b421a2dc65448c46f3198a622b0aaafd559b0012a1323974d21bdc90eb078',
 'v6_release_cards.py': '45f9f677789b52b07f0394509e4d82f7c1645b3d9204b34b90a7492b5b97e204',
 'v6_runall_controller.py': '1ba4f647e9997822ec907458dbf121ea9ce2e2b66f9c2f95fe28a66a5a2bb241',
 'v6_storage_account.py': '87aa4bfaec0d4cc0787abeb48eb854fa25cd12b4aecd9b3bee5cf6d94c3db2ec',
 'v6_topk.py': '883299547296f4f28df71718eacb6ee0cc59b00501eca529dbda3611a7babf87',
 'v6_worker.py': '5f1ea1441cc9b29f0c099fea9c20423c3ebe2bf95f3c62286760cc80567fde4d',
 'v6_workflow.py': '9298abacfb3f663bd35bc7171d7e22c67baa968c5ab50fcc43e1db3bd5bfe6c5'}

def ranked_identity_sources(actual):
    """Preserve only the exact existing Top512 identity under this recorded operational amendment."""
    identity_sources(actual)
    return copy.deepcopy(RANKED_BASELINE_SOURCES)
