"""Merge, independently reload, and publish the complete native 9B VLM.

Full weights stay outside CampaignStore archives. Only small evidence/receipts
enter the private resumable cache; a reset before publication redoes the merge.
Heavy GPU libraries are imported only in the worker that owns the model.
"""
from __future__ import annotations
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time

import v5_student as student
from v5_storage import _owned_path, safe_member

SCHEMA = 'rl43d-full-model-export-v5.0'
MANIFEST = 'export/full_model_manifest.json'
EVIDENCE = 'full_model_export.json'
MODEL_DIR = 'merged_model'
RECEIPT = 'hub/full_model_receipt.json'
BASE_MODEL, BASE_REVISION = student.BASE_MODEL, student.BASE_REVISION

# Exact Apache-2.0 license bytes from the pinned official Qwen3.5-9B revision.
BASE_MODEL_LICENSE_SHA256 = 'bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a'
BASE_MODEL_LICENSE_TEXT = (
    '\r\n'
    '                                 Apache License\r\n'
    '                           Version 2.0, January 2004\r\n'
    '                        http://www.apache.org/licenses/\r\n'
    '\r\n'
    '   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION\r\n'
    '\r\n'
    '   1. Definitions.\r\n'
    '\r\n'
    '      "License" shall mean the terms and conditions for use, reproduction,\r\n'
    '      and distribution as defined by Sections 1 through 9 of this document.\r\n'
    '\r\n'
    '      "Licensor" shall mean the copyright owner or entity authorized by\r\n'
    '      the copyright owner that is granting the License.\r\n'
    '\r\n'
    '      "Legal Entity" shall mean the union of the acting entity and all\r\n'
    '      other entities that control, are controlled by, or are under common\r\n'
    '      control with that entity. For the purposes of this definition,\r\n'
    '      "control" means (i) the power, direct or indirect, to cause the\r\n'
    '      direction or management of such entity, whether by contract or\r\n'
    '      otherwise, or (ii) ownership of fifty percent (50%) or more of the\r\n'
    '      outstanding shares, or (iii) beneficial ownership of such entity.\r\n'
    '\r\n'
    '      "You" (or "Your") shall mean an individual or Legal Entity\r\n'
    '      exercising permissions granted by this License.\r\n'
    '\r\n'
    '      "Source" form shall mean the preferred form for making modifications,\r\n'
    '      including but not limited to software source code, documentation\r\n'
    '      source, and configuration files.\r\n'
    '\r\n'
    '      "Object" form shall mean any form resulting from mechanical\r\n'
    '      transformation or translation of a Source form, including but\r\n'
    '      not limited to compiled object code, generated documentation,\r\n'
    '      and conversions to other media types.\r\n'
    '\r\n'
    '      "Work" shall mean the work of authorship, whether in Source or\r\n'
    '      Object form, made available under the License, as indicated by a\r\n'
    '      copyright notice that is included in or attached to the work\r\n'
    '      (an example is provided in the Appendix below).\r\n'
    '\r\n'
    '      "Derivative Works" shall mean any work, whether in Source or Object\r\n'
    '      form, that is based on (or derived from) the Work and for which the\r\n'
    '      editorial revisions, annotations, elaborations, or other modifications\r\n'
    '      represent, as a whole, an original work of authorship. For the purposes\r\n'
    '      of this License, Derivative Works shall not include works that remain\r\n'
    '      separable from, or merely link (or bind by name) to the interfaces of,\r\n'
    '      the Work and Derivative Works thereof.\r\n'
    '\r\n'
    '      "Contribution" shall mean any work of authorship, including\r\n'
    '      the original version of the Work and any modifications or additions\r\n'
    '      to that Work or Derivative Works thereof, that is intentionally\r\n'
    '      submitted to Licensor for inclusion in the Work by the copyright owner\r\n'
    '      or by an individual or Legal Entity authorized to submit on behalf of\r\n'
    '      the copyright owner. For the purposes of this definition, "submitted"\r\n'
    '      means any form of electronic, verbal, or written communication sent\r\n'
    '      to the Licensor or its representatives, including but not limited to\r\n'
    '      communication on electronic mailing lists, source code control systems,\r\n'
    '      and issue tracking systems that are managed by, or on behalf of, the\r\n'
    '      Licensor for the purpose of discussing and improving the Work, but\r\n'
    '      excluding communication that is conspicuously marked or otherwise\r\n'
    '      designated in writing by the copyright owner as "Not a Contribution."\r\n'
    '\r\n'
    '      "Contributor" shall mean Licensor and any individual or Legal Entity\r\n'
    '      on behalf of whom a Contribution has been received by Licensor and\r\n'
    '      subsequently incorporated within the Work.\r\n'
    '\r\n'
    '   2. Grant of Copyright License. Subject to the terms and conditions of\r\n'
    '      this License, each Contributor hereby grants to You a perpetual,\r\n'
    '      worldwide, non-exclusive, no-charge, royalty-free, irrevocable\r\n'
    '      copyright license to reproduce, prepare Derivative Works of,\r\n'
    '      publicly display, publicly perform, sublicense, and distribute the\r\n'
    '      Work and such Derivative Works in Source or Object form.\r\n'
    '\r\n'
    '   3. Grant of Patent License. Subject to the terms and conditions of\r\n'
    '      this License, each Contributor hereby grants to You a perpetual,\r\n'
    '      worldwide, non-exclusive, no-charge, royalty-free, irrevocable\r\n'
    '      (except as stated in this section) patent license to make, have made,\r\n'
    '      use, offer to sell, sell, import, and otherwise transfer the Work,\r\n'
    '      where such license applies only to those patent claims licensable\r\n'
    '      by such Contributor that are necessarily infringed by their\r\n'
    '      Contribution(s) alone or by combination of their Contribution(s)\r\n'
    '      with the Work to which such Contribution(s) was submitted. If You\r\n'
    '      institute patent litigation against any entity (including a\r\n'
    '      cross-claim or counterclaim in a lawsuit) alleging that the Work\r\n'
    '      or a Contribution incorporated within the Work constitutes direct\r\n'
    '      or contributory patent infringement, then any patent licenses\r\n'
    '      granted to You under this License for that Work shall terminate\r\n'
    '      as of the date such litigation is filed.\r\n'
    '\r\n'
    '   4. Redistribution. You may reproduce and distribute copies of the\r\n'
    '      Work or Derivative Works thereof in any medium, with or without\r\n'
    '      modifications, and in Source or Object form, provided that You\r\n'
    '      meet the following conditions:\r\n'
    '\r\n'
    '      (a) You must give any other recipients of the Work or\r\n'
    '          Derivative Works a copy of this License; and\r\n'
    '\r\n'
    '      (b) You must cause any modified files to carry prominent notices\r\n'
    '          stating that You changed the files; and\r\n'
    '\r\n'
    '      (c) You must retain, in the Source form of any Derivative Works\r\n'
    '          that You distribute, all copyright, patent, trademark, and\r\n'
    '          attribution notices from the Source form of the Work,\r\n'
    '          excluding those notices that do not pertain to any part of\r\n'
    '          the Derivative Works; and\r\n'
    '\r\n'
    '      (d) If the Work includes a "NOTICE" text file as part of its\r\n'
    '          distribution, then any Derivative Works that You distribute must\r\n'
    '          include a readable copy of the attribution notices contained\r\n'
    '          within such NOTICE file, excluding those notices that do not\r\n'
    '          pertain to any part of the Derivative Works, in at least one\r\n'
    '          of the following places: within a NOTICE text file distributed\r\n'
    '          as part of the Derivative Works; within the Source form or\r\n'
    '          documentation, if provided along with the Derivative Works; or,\r\n'
    '          within a display generated by the Derivative Works, if and\r\n'
    '          wherever such third-party notices normally appear. The contents\r\n'
    '          of the NOTICE file are for informational purposes only and\r\n'
    '          do not modify the License. You may add Your own attribution\r\n'
    '          notices within Derivative Works that You distribute, alongside\r\n'
    '          or as an addendum to the NOTICE text from the Work, provided\r\n'
    '          that such additional attribution notices cannot be construed\r\n'
    '          as modifying the License.\r\n'
    '\r\n'
    '      You may add Your own copyright statement to Your modifications and\r\n'
    '      may provide additional or different license terms and conditions\r\n'
    '      for use, reproduction, or distribution of Your modifications, or\r\n'
    '      for any such Derivative Works as a whole, provided Your use,\r\n'
    '      reproduction, and distribution of the Work otherwise complies with\r\n'
    '      the conditions stated in this License.\r\n'
    '\r\n'
    '   5. Submission of Contributions. Unless You explicitly state otherwise,\r\n'
    '      any Contribution intentionally submitted for inclusion in the Work\r\n'
    '      by You to the Licensor shall be under the terms and conditions of\r\n'
    '      this License, without any additional terms or conditions.\r\n'
    '      Notwithstanding the above, nothing herein shall supersede or modify\r\n'
    '      the terms of any separate license agreement you may have executed\r\n'
    '      with Licensor regarding such Contributions.\r\n'
    '\r\n'
    '   6. Trademarks. This License does not grant permission to use the trade\r\n'
    '      names, trademarks, service marks, or product names of the Licensor,\r\n'
    '      except as required for reasonable and customary use in describing the\r\n'
    '      origin of the Work and reproducing the content of the NOTICE file.\r\n'
    '\r\n'
    '   7. Disclaimer of Warranty. Unless required by applicable law or\r\n'
    '      agreed to in writing, Licensor provides the Work (and each\r\n'
    '      Contributor provides its Contributions) on an "AS IS" BASIS,\r\n'
    '      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or\r\n'
    '      implied, including, without limitation, any warranties or conditions\r\n'
    '      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A\r\n'
    '      PARTICULAR PURPOSE. You are solely responsible for determining the\r\n'
    '      appropriateness of using or redistributing the Work and assume any\r\n'
    '      risks associated with Your exercise of permissions under this License.\r\n'
    '\r\n'
    '   8. Limitation of Liability. In no event and under no legal theory,\r\n'
    '      whether in tort (including negligence), contract, or otherwise,\r\n'
    '      unless required by applicable law (such as deliberate and grossly\r\n'
    '      negligent acts) or agreed to in writing, shall any Contributor be\r\n'
    '      liable to You for damages, including any direct, indirect, special,\r\n'
    '      incidental, or consequential damages of any character arising as a\r\n'
    '      result of this License or out of the use or inability to use the\r\n'
    '      Work (including but not limited to damages for loss of goodwill,\r\n'
    '      work stoppage, computer failure or malfunction, or any and all\r\n'
    '      other commercial damages or losses), even if such Contributor\r\n'
    '      has been advised of the possibility of such damages.\r\n'
    '\r\n'
    '   9. Accepting Warranty or Additional Liability. While redistributing\r\n'
    '      the Work or Derivative Works thereof, You may choose to offer,\r\n'
    '      and charge a fee for, acceptance of support, warranty, indemnity,\r\n'
    '      or other liability obligations and/or rights consistent with this\r\n'
    '      License. However, in accepting such obligations, You may act only\r\n'
    '      on Your own behalf and on Your sole responsibility, not on behalf\r\n'
    '      of any other Contributor, and only if You agree to indemnify,\r\n'
    '      defend, and hold each Contributor harmless for any liability\r\n'
    '      incurred by, or claims asserted against, such Contributor by reason\r\n'
    '      of your accepting any such warranty or additional liability.\r\n'
    '\r\n'
    '   END OF TERMS AND CONDITIONS\r\n'
    '\r\n'
    '   APPENDIX: How to apply the Apache License to your work.\r\n'
    '\r\n'
    '      To apply the Apache License to your work, attach the following\r\n'
    '      boilerplate notice, with the fields enclosed by brackets "[]"\r\n'
    "      replaced with your own identifying information. (Don't include\r\n"
    '      the brackets!)  The text should be enclosed in the appropriate\r\n'
    '      comment syntax for the file format. We also recommend that a\r\n'
    '      file or class name and description of purpose be included on the\r\n'
    '      same "printed page" as the copyright notice for easier\r\n'
    '      identification within third-party archives.\r\n'
    '\r\n'
    '   Copyright 2026 Alibaba Cloud\r\n'
    '\r\n'
    '   Licensed under the Apache License, Version 2.0 (the "License");\r\n'
    '   you may not use this file except in compliance with the License.\r\n'
    '   You may obtain a copy of the License at\r\n'
    '\r\n'
    '       http://www.apache.org/licenses/LICENSE-2.0\r\n'
    '\r\n'
    '   Unless required by applicable law or agreed to in writing, software\r\n'
    '   distributed under the License is distributed on an "AS IS" BASIS,\r\n'
    '   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\r\n'
    '   See the License for the specific language governing permissions and\r\n'
    '   limitations under the License.'
)


def tracked_file(store, output, relative, *, required=True, expected_sha256=None):
    """Only successful cache commits may authorize reuse of local evidence."""
    root = Path(output).resolve()
    entry = store.state.get('files', {}).get(relative)
    if entry is None:
        if required: raise RuntimeError('Unverified required artifact: ' + str(relative))
        return None
    path = _owned_path(root, relative)
    if not isinstance(entry, dict) or type(entry.get('size')) is not int or not re.fullmatch(r'[0-9a-f]{64}', str(entry.get('sha256', ''))):
        raise RuntimeError('Invalid tracked artifact descriptor: ' + str(relative))
    if not path.is_file() or path.stat().st_size != entry['size'] or student.file_sha256(path) != entry['sha256']:
        raise RuntimeError('Tracked artifact is missing or changed: ' + str(relative))
    if expected_sha256 is not None and expected_sha256 != entry['sha256']:
        raise RuntimeError('Artifact reference differs from its committed checksum: ' + str(relative))
    return path


def _tracked_json(store, output, relative, *, required=True, expected_sha256=None):
    path = tracked_file(store, output, relative, required=required, expected_sha256=expected_sha256)
    return None if path is None else json.loads(path.read_text(encoding='utf-8'))


def _selected_adapter(cfg, output, store):
    state = store.state.get('training', {})
    if type(state.get('selected_step')) is not int or state['selected_step'] <= 0:
        raise RuntimeError('A positive-step selected trained checkpoint is required for full-model export.')
    relative = state.get('selected_adapter_path')
    path = _owned_path(output, relative, allow_directory=True)
    names = [name for name in store.state.get('files', {}) if name.startswith(relative + '/')]
    if not names or relative + '/adapter_config.json' not in names:
        raise RuntimeError('The selected adapter has no verified configuration or files.')
    for name in names: tracked_file(store, output, name)
    if any(p.is_symlink() or p.relative_to(output).as_posix() not in store.state['files'] for p in path.rglob('*') if p.is_file()):
        raise RuntimeError('Untracked files occur inside the selected adapter directory.')
    digest = student._adapter_digest(path)
    if digest != state.get('selected_adapter_sha256'):
        raise RuntimeError('Selected adapter bytes differ from the training selection.')
    return path, {'selected_adapter_sha256': digest, 'selected_step': state['selected_step'],
                  'base_model': BASE_MODEL, 'base_revision': BASE_REVISION}


def _template(processor, tokenizer):
    value = getattr(processor, 'chat_template', None) or getattr(tokenizer, 'chat_template', None)
    if not isinstance(value, str) or not value: raise RuntimeError('Native chat template is missing.')
    return hashlib.sha256(value.encode()).hexdigest()


def _native_config(config):
    value = config.to_dict() if hasattr(config, 'to_dict') else dict(config)
    text, vision = value.get('text_config'), value.get('vision_config')
    if value.get('model_type') != 'qwen3_5' or not isinstance(text, dict) or not isinstance(vision, dict):
        raise RuntimeError('Full model must preserve the native Qwen3.5 text and vision configuration.')
    if text.get('max_position_embeddings') != 262144 or value.get('image_token_id') != 248056:
        raise RuntimeError('Native context limit or image token identity changed during export.')
    if value.get('quantization_config') or text.get('quantization_config'):
        raise RuntimeError('The public full model must use unquantized BF16 weights.')
    native = {'model_type': value['model_type'], 'architectures': value.get('architectures'),
            'text_config': text, 'vision_config': vision, 'image_token_id': value['image_token_id'],
            'video_token_id': value.get('video_token_id')}
    # PreTrainedConfig uses integer id2label keys in memory. JSON manifests use
    # strings. Compare their canonical serialized meaning across processes.
    return json.loads(json.dumps(native,ensure_ascii=False,allow_nan=False))


def _assert_full_model(model):
    if getattr(model, 'is_loaded_in_4bit', False) or getattr(model, 'is_loaded_in_8bit', False):
        raise RuntimeError('Full-model export/reload unexpectedly uses quantized weights.')
    names = [name for name, _ in model.named_parameters()]
    if any('lora_' in name or 'adapter_' in name for name in names) or type(model).__name__.startswith('PeftModel'):
        raise RuntimeError('A PEFT wrapper or adapter tensors remain in the full model.')
    if not any('visual.' in name or 'vision_model.' in name for name in names):
        raise RuntimeError('The full native vision encoder is absent.')
    if not any('language_model.' in name for name in names):
        raise RuntimeError('The full native language model is absent.')
    return _native_config(model.config)


def _probe(model, tokenizer, torch, input_ids=None, columns=None):
    """A bounded numerical sanity check, never a visual-performance claim."""
    if input_ids is None:
        text = ('A red cube stands on a pale floor beneath a blue sky. ' * 12)
        input_ids = tokenizer.encode(text, add_special_tokens=False)[:32]
    if len(input_ids) != 32: raise RuntimeError('The fixed export probe must have exactly 32 tokens.')
    device = model.get_input_embeddings().weight.device
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        result = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True)
        logits = result.logits.detach().float()
        if tuple(logits.shape[:2]) != (1, 32) or not bool(torch.isfinite(logits).all().item()):
            raise RuntimeError('The fixed export probe returned invalid/nonfinite logits.')
        vocabulary = int(logits.shape[-1])
        if columns is None: columns = sorted({int(i * (vocabulary - 1) / 127) for i in range(128)})
        chosen = torch.tensor(columns, dtype=torch.long, device=logits.device)
        probe = {'verified': True, 'input_ids': list(input_ids), 'tokens': 32, 'vocabulary': vocabulary,
                 'finite': True, 'logit_min': float(logits.min().item()), 'logit_max': float(logits.max().item()),
                 'logit_mean': float(logits.mean().item()), 'logit_std': float(logits.std().item()),
                 'top1_ids': logits.argmax(-1)[0].cpu().tolist(), 'sample_columns': list(columns),
                 'sample_logits': logits[0].index_select(-1, chosen).cpu().tolist()}
    del result, logits, ids
    return probe


def _compare_probes(before, after, *, merge):
    if before['input_ids'] != after['input_ids'] or before['sample_columns'] != after['sample_columns'] or before['vocabulary'] != after['vocabulary']:
        raise RuntimeError('Export verification probes use different inputs or vocabulary.')
    left = [float(x) for row in before['sample_logits'] for x in row]
    right = [float(x) for row in after['sample_logits'] for x in row]
    if len(left) != len(right) or not left or not all(math.isfinite(x) for x in left + right):
        raise RuntimeError('Invalid numeric probe evidence.')
    error = math.sqrt(sum((a-b)**2 for a,b in zip(left,right)) / len(left))
    scale = math.sqrt(sum(a*a for a in left) / len(left))
    agreement = sum(a == b for a,b in zip(before['top1_ids'],after['top1_ids'])) / 32
    relative = error / max(scale, 1e-8)
    # The merge rounds BF16 weights. The fresh load also changes from Unsloth
    # kernels to native Transformers SDPA; neither is a bitwise comparison.
    minimum, tolerance = (.875, .05) if merge else (.875, .06)
    result = {'verified': agreement >= minimum and relative <= tolerance, 'top1_agreement': agreement,
              'sampled_logit_relative_rmse': relative, 'sampled_logit_max_abs_error': max(abs(a-b) for a,b in zip(left,right)),
              'minimum_top1_agreement': minimum, 'maximum_relative_rmse': tolerance,
              'rounding_note': 'BF16 rounding and operation-order differences are allowed; bitwise equivalence is not claimed.',
              'scope': '32-token numerical sanity check; not a quality benchmark.'}
    fields=('finite','tokens','vocabulary','logit_min','logit_max','logit_mean','logit_std')
    result.update(before_logit_statistics={key:before[key] for key in fields},
                  after_logit_statistics={key:after[key] for key in fields},
                  fixed_input_ids_sha256=student.json_sha256(before['input_ids']),
                  backend_transition='Unsloth BF16 adapter to merged BF16' if merge else 'Unsloth BF16 to native Transformers BF16 SDPA')
    if not result['verified']: raise RuntimeError('Full-model numerical verification failed: ' + json.dumps(result))
    return result


def _inventory(folder, expected_parameters=None):
    from v5_hub import _validate_safetensors
    folder = Path(folder)
    paths = [p for p in folder.rglob('*') if p.is_file()]
    if any(p.is_symlink() for p in folder.rglob('*')): raise RuntimeError('Native export contains a symbolic link.')
    if any(p.name.startswith('adapter_') or p.suffix == '.bin' for p in paths):
        raise RuntimeError('Native export must contain only complete safetensors, without adapter/binary weight files.')
    names = {p.relative_to(folder).as_posix() for p in paths}
    if not {'config.json','tokenizer_config.json','tokenizer.json'}.issubset(names) or not names.intersection({'preprocessor_config.json','processor_config.json'}):
        raise RuntimeError('The full export is missing native model, tokenizer, or image-processor assets.')
    _native_config(json.loads((folder/'config.json').read_text(encoding='utf-8')))
    weights = sorted(p for p in paths if p.suffix == '.safetensors')
    if not weights or any(not re.fullmatch(r'model(?:-\d{5}-of-\d{5})?\.safetensors', p.name) for p in weights):
        raise RuntimeError('No standard full-model safetensors shards were saved.')
    tensors, total = {}, 0
    for path in weights:
        info = _validate_safetensors(path)
        for name in info['tensor_names']:
            if name in tensors or 'lora_' in name or 'adapter_' in name:
                raise RuntimeError('Export contains duplicate or adapter tensors.')
            tensors[name] = path.name
        total += info['tensor_elements']
    if not any('visual.' in name or 'vision_model.' in name for name in tensors) or not any('language_model.' in name for name in tensors):
        raise RuntimeError('Saved full weights lack native vision or language tensors.')
    if expected_parameters is not None and total < .99 * expected_parameters:
        raise RuntimeError('Saved weight tensors omit a substantial part of the loaded native model.')
    index = folder/'model.safetensors.index.json'
    if index.is_file():
        if json.loads(index.read_text(encoding='utf-8')).get('weight_map') != tensors:
            raise RuntimeError('Full-model shard index does not match the actual tensor inventory.')
    elif len(weights) != 1 or weights[0].name != 'model.safetensors':
        raise RuntimeError('Sharded full-model weights require a complete index.')
    files = {p.relative_to(folder).as_posix(): {'size':p.stat().st_size,'sha256':student.file_sha256(p)} for p in sorted(paths)}
    return files, {'tensor_count':len(tensors),'tensor_elements':total,'weight_files':len(weights),
                   'weight_bytes':sum(p.stat().st_size for p in weights)}


def _check_files(folder, files):
    if not isinstance(files, dict) or not files: raise RuntimeError('Full-model file manifest is empty.')
    for name, item in files.items():
        path = _owned_path(Path(folder), name)
        if not isinstance(item, dict) or type(item.get('size')) is not int or item['size'] <= 0 or not re.fullmatch(r'[0-9a-f]{64}', str(item.get('sha256',''))):
            raise RuntimeError('Invalid full-model file descriptor.')
        if not path.is_file() or path.stat().st_size != item['size'] or student.file_sha256(path) != item['sha256']:
            raise RuntimeError('Full-model file is missing or changed: ' + name)
    return True


def _read_manifest(output, store):
    state = store.state.get('full_model_export', {})
    if not state.get('manifest_path'): return None
    manifest = _tracked_json(store, output, state['manifest_path'], expected_sha256=state.get('manifest_sha256'))
    if not isinstance(manifest, dict) or manifest.get('schema') != SCHEMA:
        raise RuntimeError('Invalid full-model export manifest.')
    for key in ('selected_adapter_sha256','selected_step','base_revision'):
        if manifest.get(key) != state.get(key): raise RuntimeError('Export state and manifest disagree: ' + key)
    return manifest


def local_export_ready(cfg, output, store):
    """A phase flag alone cannot make 18GB of ephemeral files durable."""
    manifest = _read_manifest(Path(output).resolve(), store)
    if manifest is None: return False
    try: return _check_files(Path(output)/MODEL_DIR, manifest['files'])
    except RuntimeError: return False


def verified_full_receipt(cfg, output, store):
    state = store.state.get('full_model_export', {})
    receipt = state.get('receipt')
    student.verified_receipt(receipt)
    if not re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', str(receipt.get('commit_sha',''))):
        raise RuntimeError('Full-model receipt lacks an immutable Hub commit.')
    if receipt.get('artifact_kind') != 'complete_merged_model' or receipt.get('requires_peft_to_load') is not False:
        raise RuntimeError('The publication receipt does not describe a standalone full model.')
    if receipt.get('repo_id') != cfg.get('hf_repo_id'):
        raise RuntimeError('Full-model receipt points to a different destination repository.')
    if state.get('status') != 'published' or state.get('fresh_reload_verified') is not True:
        raise RuntimeError('No independently reloaded, published full model is available.')
    recorded = _tracked_json(store, output, state.get('receipt_path',RECEIPT))
    if recorded != receipt: raise RuntimeError('Full-model receipt differs from its verified private-cache copy.')
    files = receipt.get('files')
    if not isinstance(files, dict) or not files or not any(n.endswith('.safetensors') for n in files):
        raise RuntimeError('Full-model receipt has no native-weight checksums.')
    if any(not safe_member(n) or Path(n).name.startswith('adapter_') for n in files):
        raise RuntimeError('Full-model receipt contains unsafe or adapter file names.')
    selection = store.state.get('training', {})
    if state.get('selected_adapter_sha256') != selection.get('selected_adapter_sha256') or state.get('selected_step') != selection.get('selected_step'):
        raise RuntimeError('Published full model does not match the selected trained checkpoint.')
    return receipt


def _load_native(cfg, model_name, *, revision=None, local=False):
    """Exercise the ordinary Transformers loader promised to model users."""
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Full-model verification requires a BF16 CUDA runtime.')
    from v5_native_kernels import require_native_kernels
    kernel_evidence=require_native_kernels()
    print('[export] loading complete native BF16 weights with verified optimized kernels: '+str(model_name),flush=True)
    kwargs={'trust_remote_code':False,'local_files_only':local}
    if revision is not None:kwargs['revision']=revision
    if not local:kwargs['token']=os.environ.get('HF_TOKEN')
    processor=AutoProcessor.from_pretrained(str(model_name),**kwargs)
    model=AutoModelForImageTextToText.from_pretrained(str(model_name),dtype=torch.bfloat16,
        device_map={'':0},attn_implementation='sdpa',**kwargs)
    loaded_revision=getattr(model.config,'_commit_hash',None)
    if revision is not None and loaded_revision is not None and loaded_revision!=revision:
        raise RuntimeError('Native model loader used a different Hub revision.')
    tokenizer = getattr(processor,'tokenizer',processor)
    tokenizer.model_max_length = 262144
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    for parameter in model.parameters(): parameter.requires_grad_(False)
    model.eval(); _assert_full_model(model)
    model._rl43d_native_kernel_evidence=kernel_evidence
    return model, processor, tokenizer, torch, None


def _load_full_local(cfg, folder):
    """Load only complete local native weights, without an adapter attachment."""
    if (Path(folder)/'adapter_config.json').exists(): raise RuntimeError('Adapter config is forbidden in a full-model reload.')
    return _load_native(cfg,folder,local=True)


def _load_base_native(cfg):
    return _load_native(cfg,BASE_MODEL,revision=BASE_REVISION,local=False)


def _release_memory(torch, model):
    if torch is not None and model is not None: student._clear_memory(torch, model)
    gc.collect()


def export_model(cfg, output, store):
    cfg = student.resolve_config(cfg); output = Path(output).resolve()
    prior = store.state.get('full_model_export', {})
    if prior.get('status') == 'published':
        receipt = verified_full_receipt(cfg, output, store)
        return {'status':'completed','already_published':True,'receipt':receipt}
    adapter, selection = _selected_adapter(cfg, output, store)
    if local_export_ready(cfg, output, store):
        if prior.get('selected_adapter_sha256') != selection['selected_adapter_sha256']:
            raise RuntimeError('A local export belongs to a different selected checkpoint.')
        return {'status':'completed','local_export_ready':True,'manifest':_read_manifest(output,store)}
    staging = _owned_path(output, 'merged_model_staging', allow_directory=True)
    if staging.exists(): shutil.rmtree(staging)
    staging.mkdir(parents=True)
    model = merged = processor = tokenizer = torch = None
    try:
        model, processor, tokenizer, torch, fast = student._load_student(cfg, adapter, False)
        native_config = _native_config(model.config); template_hash = _template(processor, tokenizer)
        before = _probe(model, tokenizer, torch)
        if not callable(getattr(model,'merge_and_unload',None)): raise RuntimeError('Selected checkpoint did not load as a mergeable adapter.')
        merged = model.merge_and_unload(safe_merge=True)
        fast.for_inference(merged); merged.eval(); _assert_full_model(merged)
        if _native_config(merged.config) != native_config: raise RuntimeError('Merge changed the native model configuration.')
        after = _probe(merged, tokenizer, torch, before['input_ids'], before['sample_columns'])
        comparison = _compare_probes(before, after, merge=True)
        expected_parameters = sum(int(p.numel()) for p in merged.parameters())
        merged.save_pretrained(staging, safe_serialization=True, max_shard_size='4GB')
        processor.save_pretrained(staging)
        if tokenizer is not processor: tokenizer.save_pretrained(staging)
        evidence = {'schema':SCHEMA, **selection, 'model_format':'complete_native_bf16_safetensors',
                    'merge_verification':comparison,'reload_verification':{'verified':False,'status':'awaiting_fresh_process'},
                    'native_config':native_config,'template_sha256':template_hash,
                    'export_process':{'pid':os.getpid(),'session_id':cfg.get('session_id')},
                    'expected_parameter_elements':expected_parameters}
        from v5_hub import _write_json
        from v5_generation import SCENE_SYSTEM_PROMPT
        adapter_relative=adapter.relative_to(output).as_posix()
        for name in ('generation_contract.json','experiment_config.json','training_metadata.json'):
            value=_tracked_json(store,output,adapter_relative+'/'+name)
            if not isinstance(value,dict):raise RuntimeError('Selected adapter metadata must be an object: '+name)
            if name=='generation_contract.json':
                if value.get('base_revision')!=BASE_REVISION or value.get('enable_thinking') is not True or value.get('max_seq_length')!=262144:
                    raise RuntimeError('Selected adapter has an incompatible canonical generation contract.')
                value={**value,'system_prompt':SCENE_SYSTEM_PROMPT,'public_artifact_kind':'complete_merged_model',
                       'requires_peft_to_load':False,'release_inference_backend':'transformers_native_sdpa'}
            _write_json(staging/name,value)
        license_bytes=BASE_MODEL_LICENSE_TEXT.encode('utf-8')
        if hashlib.sha256(license_bytes).hexdigest()!=BASE_MODEL_LICENSE_SHA256:
            raise RuntimeError("Embedded base-model license checksum mismatch.")
        (staging/"LICENSE").write_bytes(license_bytes)
        _write_json(staging/EVIDENCE,evidence)
        files, weights = _inventory(staging, expected_parameters)
        manifest = {**evidence,'files':files,'weights':weights,'model_path':MODEL_DIR}
        destination = _owned_path(output, MODEL_DIR, allow_directory=True)
        if destination.exists(): shutil.rmtree(destination)
        staging.replace(destination)
        probe_path = output/'export/merge_probe.json'
        student.write_json(probe_path,{'before_merge':before,'after_merge':after,'comparison':comparison})
        student.write_json(output/MANIFEST,manifest)
        state = {**selection,'status':'local_export_ready','model_path':MODEL_DIR,'manifest_path':MANIFEST,
                 'manifest_sha256':student.file_sha256(output/MANIFEST),'fresh_reload_verified':False,
                 'export_process':evidence['export_process'],'merge_verification':comparison}
        student.verified_receipt(store.save([output/MANIFEST,probe_path],{'full_model_export':state},'full-model merge evidence; weights await publication'))
        return {'status':'completed','local_export_ready':True,'manifest':manifest}
    finally:
        _release_memory(torch, merged if merged is not None else model)
        del merged, model, processor, tokenizer
        gc.collect()


def _multimodal_probe(model, processor, torch):
    from PIL import Image
    image = Image.new('RGB',(128,128),(220,35,35))
    messages = [{'role':'user','content':[{'type':'image','image':image},
                 {'type':'text','text':'Name the dominant color in this image.'}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = processor(text=[prompt], images=[image], return_tensors='pt', padding=True,
                       min_pixels=32*32, max_pixels=128*128)
    if 'pixel_values' not in inputs or 'image_grid_thw' not in inputs:
        raise RuntimeError('Reloaded native processor did not encode the image.')
    image_tokens = int((inputs['input_ids'] == 248056).sum().item())
    if not 0 < image_tokens <= 256 or int(inputs['input_ids'].shape[-1]) > 512:
        raise RuntimeError('Multimodal reload sanity check exceeded its bounded input contract.')
    device = model.get_input_embeddings().weight.device
    inputs = {key: value.to(device=device, dtype=torch.bfloat16) if key == 'pixel_values'
              else value.to(device) for key,value in inputs.items()}
    with torch.inference_mode():
        result = model(**inputs, use_cache=False, return_dict=True, logits_to_keep=1)
        logits = result.logits.detach().float()
        if not bool(torch.isfinite(logits).all().item()): raise RuntimeError('Full-model image forward returned nonfinite logits.')
        record = {'verified':True,'image_size':[128,128],'image_token_id':248056,'image_tokens':image_tokens,
                  'input_tokens':int(inputs['input_ids'].shape[-1]),'logit_shape':list(logits.shape),
                  'top1_token_id':int(logits[0,-1].argmax().item()),'finite':True,
                  'scope':'Synthetic-image processor and forward smoke test; not a visual-quality benchmark.'}
    del result, logits, inputs
    return record


def verify_export_and_publish(cfg, output, store):
    cfg = student.resolve_config(cfg); output = Path(output).resolve()
    if store.state.get('full_model_export',{}).get('status') == 'published':
        return {'status':'completed','receipt':verified_full_receipt(cfg,output,store),'already_published':True}
    manifest = _read_manifest(output, store)
    if manifest is None or not local_export_ready(cfg, output, store):
        return {'status':'needs_reexport','reason':'Local full weights are absent or differ; rerun export from the verified private selected adapter.'}
    process = manifest.get('export_process', {})
    if process.get('session_id') == cfg.get('session_id') and process.get('pid') == os.getpid():
        raise RuntimeError('Full-model verification must run in a fresh process after the merge worker exits.')
    model = processor = tokenizer = torch = None
    try:
        folder = output/MODEL_DIR
        probe = _tracked_json(store,output,'export/merge_probe.json')
        model, processor, tokenizer, torch, fast = _load_full_local(cfg,folder)
        if _native_config(model.config) != manifest['native_config']:
            raise RuntimeError('Fresh full-model reload changed native text/vision configuration.')
        if _template(processor,tokenizer) != manifest['template_sha256']:
            raise RuntimeError('Fresh full-model reload changed the canonical chat template.')
        reference = probe['after_merge']
        reloaded = _probe(model,tokenizer,torch,reference['input_ids'],reference['sample_columns'])
        numerical = _compare_probes(reference,reloaded,merge=False)
        multimodal = _multimodal_probe(model,processor,torch)
        verification = {'verified':True,'fresh_process':True,'pid':os.getpid(),'session_id':cfg.get('session_id'),
                        'text_forward':numerical,'image_forward':multimodal,'native_config_preserved':True,
                        'chat_template_preserved':True,'requires_peft_to_load':False,
                        'backend':'transformers_native_sdpa','torch_version':str(torch.__version__),
                        'cuda_version':str(torch.version.cuda)}
        evidence = json.loads((folder/EVIDENCE).read_text(encoding='utf-8'))
        evidence['reload_verification'] = verification
        from v5_hub import _write_json
        _write_json(folder/EVIDENCE,evidence)
        files, weights = _inventory(folder,manifest['expected_parameter_elements'])
        manifest.update(files=files,weights=weights,reload_verification=verification)
        student.write_json(output/MANIFEST,manifest)
        reload_path = output/'export/reload_verification.json'
        student.write_json(reload_path,{'verification':verification,'text_probe':reloaded})
        # Commit metadata before the large upload, keeping all full shards out
        # of resumable ZIP archives. A reset here must redo local verification.
        updates = {**store.state['full_model_export'],'status':'reload_verified_local',
                   'manifest_sha256':student.file_sha256(output/MANIFEST),'fresh_reload_verified':True,
                   'reload_verification':verification}
        student.verified_receipt(store.save([output/MANIFEST,reload_path],{'full_model_export':updates},'fresh full-model reload evidence'))
        metadata = {**{k:manifest[k] for k in ('selected_adapter_sha256','selected_step','base_model','base_revision')},
                    'artifact_kind':'complete_merged_model','requires_peft_to_load':False,
                    'merge_verification':manifest['merge_verification'],'reload_verification':verification,
                    'template_sha256':manifest['template_sha256'],'export_manifest_sha256':student.file_sha256(output/MANIFEST)}
        receipt = store.model_publisher.publish_full_model(folder,metadata=metadata)
        student.verified_receipt(receipt)
        if not re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}',str(receipt.get('commit_sha',''))):
            raise RuntimeError('Full-model publisher did not return an immutable commit.')
        if receipt.get('artifact_kind') != 'complete_merged_model' or receipt.get('requires_peft_to_load') is not False:
            raise RuntimeError('Publisher did not verify a standalone complete model.')
        if receipt.get('repo_id') != cfg.get('hf_repo_id'): raise RuntimeError('Full model was published to an unexpected repository.')
        for name, info in manifest['files'].items():
            remote = receipt.get('files',{}).get(name,{})
            if remote.get('sha256') != info['sha256'] or remote.get('size') != info['size']:
                raise RuntimeError('Publication receipt does not cover the exact verified full-model bytes: '+name)
        student.write_json(output/RECEIPT,receipt)
        updates.update(status='published',receipt=receipt,receipt_path=RECEIPT,
                       receipt_sha256=student.file_sha256(output/RECEIPT))
        student.verified_receipt(store.save([output/RECEIPT],{'full_model_export':updates},'verified complete model publication receipt'))
        return {'status':'completed','receipt':receipt,'merge_verification':manifest['merge_verification'],
                'reload_verification':verification}
    finally:
        _release_memory(torch,model)
        del model,processor,tokenizer
        gc.collect()


def ensure_full_model_files(cfg, output, store):
    """Materialize only hash-bound files from the immutable published receipt."""
    output = Path(output).resolve(); receipt = verified_full_receipt(cfg,output,store)
    folder = _owned_path(output,MODEL_DIR,allow_directory=True)
    folder.mkdir(parents=True,exist_ok=True)
    files = receipt['files']
    for name, info in files.items():
        target = _owned_path(folder,name,create_parents=True)
        if not isinstance(info,dict) or type(info.get('size')) is not int or info['size']<=0 or not re.fullmatch(r'[0-9a-f]{64}',str(info.get('sha256',''))):
            raise RuntimeError('Invalid published full-model byte descriptor.')
        if target.is_file() and target.stat().st_size==info['size'] and student.file_sha256(target)==info['sha256']: continue
        cached = Path(store.model_publisher.download(repo_id=receipt['repo_id'],filename=name,
                         revision=receipt['commit_sha'],repo_type='model'))
        if not cached.is_file() or cached.stat().st_size!=info['size'] or student.file_sha256(cached)!=info['sha256']:
            raise RuntimeError('Downloaded full-model bytes failed receipt verification: '+name)
        temporary = target.with_name(target.name+'.verified-download')
        temporary.unlink(missing_ok=True)
        try: os.link(cached.resolve(),temporary)
        except OSError: shutil.copyfile(cached,temporary)
        temporary.replace(target)
    # Unexpected native loaders or stale shards could change from_pretrained.
    extras = [p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file() and p.relative_to(folder).as_posix() not in files]
    if extras: raise RuntimeError('Unreceipted files remain in the native full-model directory: '+', '.join(extras[:8]))
    _check_files(folder,files)
    _native_config(json.loads((folder/'config.json').read_text(encoding='utf-8')))
    return folder,receipt
