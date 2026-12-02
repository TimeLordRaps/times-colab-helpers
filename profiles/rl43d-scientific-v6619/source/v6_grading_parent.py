"""Read-only, immutable reuse of the prior campaign's rendered scene evidence."""
from pathlib import Path
import copy

class MappedReader:
    def __init__(self, reader, old_output):
        self.reader, self.output = reader, reader.output
        self.old_output = str(old_output).replace('\\', '/').rstrip('/')
    def relative(self, path):
        value = str(path).replace('\\', '/')
        if value.startswith(self.old_output + '/'): return value[len(self.old_output)+1:]
        return self.reader.relative(path)
    def file(self, path, **kwargs): return self.reader.file(self.relative(path), **kwargs)
    def json(self, path, *args, **kwargs): return self.reader.json(self.relative(path), *args, **kwargs)

class ParentRenders:
    def __init__(self, cfg, output, child):
        from v6_durable_store import Store
        from v6_curation import EvidenceImporter, write_json
        binding = child.reader.json('workflow/grading_parent.json', None, required=False)
        parent_cfg = {**cfg, 'campaign_hash': cfg['grading_parent_campaign'], 'hf_cache_repo_id': cfg['grading_parent_repo'],
                      'native_checkpoint_retention': {'enabled': False}}
        # restore=False is essential: never finish a transaction or run retention
        # in the old campaign. Read only its committed immutable snapshot.
        parent = Store(Path(output)/'parent_render_cache', parent_cfg, restore=False)
        if binding and (binding.get('repo_id') != parent.repo_id or binding.get('campaign_hash') != parent.semantic_hash):
            raise RuntimeError('The grading parent identity changed.')
        info = parent._repo_info(revision=binding['commit_sha'] if binding else None, allow_create=False)
        state, state_hash = parent._read_state(info)
        parent._adopt(state, info, state_hash)
        if binding and (binding['state_sha256'] != state_hash or binding['commit_sha'] != parent.head):
            raise RuntimeError('The pinned parent state failed verification.')
        if binding is None:
            binding = {'repo_id': parent.repo_id, 'campaign_hash': parent.semantic_hash,
                       'commit_sha': parent.head, 'state_sha256': state_hash,
                       'reuse_scope': 'source-matched executed HTML and captures; never grades, admissions, or optimizer state',
                       'parent_remote_mutations': False}
            path = write_json(Path(output)/'workflow/grading_parent.json', binding)
            receipt = child.save([path], {'workflow': {'grading_parent': binding}}, 'Freeze read-only prior-render snapshot')
            if receipt.get('verified') is not True: raise RuntimeError('Parent snapshot binding was not durable.')
        bundle = parent.reader.json('workflow/configuration.json')
        self.reader = MappedReader(parent.reader, bundle['output'])
        self.index = self.reader.json('curation/reference_index.json', {}, required=False)
        self.pending_index = self.reader.json('curation/pending_renders.json', {}, required=False)
        self.importer = EvidenceImporter(self.reader, Path(output)/'lineage/parent_v646', binding)
        self.pending = self.importer.pending
        self.parent = parent

    def get(self, ident, task):
        from v6_curation import _verify_render_html
        entry = self.index.get(ident)
        if entry:
            raw = self.reader.json(entry['record_path'])
            if raw.get('task_id') != ident: raise RuntimeError('Prior render belongs to a different task.')
            self.importer.file(entry['record_path'])
            render = raw.get('render')
        else:
            entry = self.pending_index.get(ident)
            if entry is None: return None
            if entry.get('reference_sha256') != task['reference_sha256']:
                raise RuntimeError('Prior pending render belongs to a different source.')
            render = entry.get('render')
        # Transient infrastructure failures do not get inherited as permanent outcomes.
        if not isinstance(render, dict) or render.get('success') is not True: return None
        result = self.importer.render(copy.deepcopy(render))
        _verify_render_html(result, task)
        return result
