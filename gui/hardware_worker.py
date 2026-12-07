"""Desktop preview worker for receive-only HackRF RX."""
from dataclasses import replace
from config.receiver_config import fft_size_for_rbw
from engines.hackrf_source import HackRFSource
from engines.fft_engine import FFTSpectrumEngine
from engines.measurement_engine import MeasurementEngine
from engines.detection_engine import SignalDetectionEngine
from engines.rf_analysis_engine import RFAnalysisEngine
from engines.waterfall_engine import WaterfallEngine
from .processing_worker import ProcessingWorker

class HardwareWorker(ProcessingWorker):
    preview_mode = True

    @staticmethod
    def _build_pipeline(config):
        if not 8e6 <= config.sample_rate_hz <= 20e6:
            raise ValueError("Select a sampled span of 8–20 MHz.")
        source = HackRFSource(center_frequency_hz=config.center_frequency_hz,
                              sample_rate_hz=config.sample_rate_hz, gain_db=config.gain_db,
                              lna_gain_db=config.lna_gain_db, vga_gain_db=config.vga_gain_db,
                              amp_enabled=config.amp_enabled, queue_blocks=32)
        try:
            # Mirror the base worker: derive the FFT size from the sample rate the
            # hardware actually accepted, so the displayed RBW (Δf = Fs / N) stays
            # true to the requested resolution even when the device rounds the rate.
            config = replace(config, sample_rate_hz=source.sample_rate_hz, gain_db=source.gain_db,
                             fft_size=fft_size_for_rbw(source.sample_rate_hz, config.requested_rbw_hz))
            fft = FFTSpectrumEngine(config.fft_size, config.sample_rate_hz,
                                    window=config.window_type, average_frames=config.average_frames)
            return (source, fft, MeasurementEngine(enbw_bins=fft.enbw_bins),
                    SignalDetectionEngine(detection_threshold_db=12, minimum_bandwidth_hz=2*config.frequency_resolution_hz),
                    RFAnalysisEngine(config.fft_size/config.sample_rate_hz,
                                     association_tolerance_hz=4*config.frequency_resolution_hz),
                    WaterfallEngine(config.waterfall_history), config)
        except Exception:
            source.close()
            raise
