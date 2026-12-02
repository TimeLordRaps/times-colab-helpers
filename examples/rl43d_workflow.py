"""Explicitly continue the registered RL43D release/experiment in Colab."""

from times_colab_helpers import ColabWorkflow

workflow = ColabWorkflow(
    work_dir="/content/RL43D_Release_Additions",
    drive_root="/content/drive/MyDrive/RL43D_RLVR_RSI",
)
result = workflow.run_all()
print(result.status, result.report_path)
