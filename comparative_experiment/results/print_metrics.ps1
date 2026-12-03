Get-ChildItem -Path "RL-RH-PP-main\comparative_experiment\results\comparison_metrics_*_agents.json" | ForEach-Object {
    Write-Host "=== $($_.Name) ==="
    $data = Get-Content $_.FullName | ConvertFrom-Json
    $data | ForEach-Object {
        Write-Host "$($_.method) | Tasks=$($_.final_throughput) | PathLen=$($_.cumulative_path_length) | Time=$($_.mean_planning_time_ms) | V=$($_.vertex_conflicts) | E=$($_.edge_conflicts) | Tot=$($_.total_conflicts)"
    }
}
