"""Use the lightweight helpers without installing an ML framework."""

from times_colab_helpers import ColabWorkflow, hardware_info

print(hardware_info(include_gpu=False))
workflow = ColabWorkflow(work_dir="./times-colab-work")
print(workflow.plan(rl=False, publish=False))
