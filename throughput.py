def simulate(seconds=3600, interval_ms=1000, output_MB_s=100,
             memory_MB_s=1500, capacity_MB=512, input_MB_s=1000, event_ms=200):
    """Periodic non-merged events. Memory writes have priority over reads."""
    size = input_MB_s * event_ms / 1000
    rate = min(output_MB_s, max(0, memory_MB_s-input_MB_s))
    pending = peak = dropped = accepted = 0
    for _ in range(0, seconds*1000, interval_ms):
        if pending + size > capacity_MB or memory_MB_s < input_MB_s:
            dropped += 1
        else:
            accepted += 1
            pending += size
        peak = max(peak, pending)
        pending = max(0, pending-rate*interval_ms/1000)
    return dict(accepted=accepted, dropped=dropped, peak_MB=peak,
                input_overload=memory_MB_s < input_MB_s)
