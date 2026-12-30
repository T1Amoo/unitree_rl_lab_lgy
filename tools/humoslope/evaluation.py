"""Metrics from independent episodes; maximum progress is averaged across trials."""
import math


def summarize(trials):
    if not trials:
        raise ValueError('No evaluation trials')
    successful = [t for t in trials if t['success']]
    mean = lambda values: sum(values)/len(values) if values else None
    return {'num_trials':len(trials), 'success_rate':len(successful)/len(trials),
        'mean_max_distance_m':mean([t['max_distance_m'] for t in trials]),
        'mean_successful_travel_time_s':mean([t['elapsed_s'] for t in successful]),
        'velocity_rmse_mps':math.sqrt(sum(t['velocity_error_sq_sum'] for t in trials)
                                    /sum(t['samples'] for t in trials)),
        'trials':trials}
