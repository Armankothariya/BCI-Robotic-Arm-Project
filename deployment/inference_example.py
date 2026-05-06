
# On-Device Inference Script
# Generated automatically for deployment

import numpy as np
from modules.on_device_inference import OnDeviceInference

# Initialize
inference = OnDeviceInference(
    model_path="deployment\model.joblib",
    scaler_path="deployment\scaler.joblib"
)

# Example usage:
# features = np.array([...])  # Your feature vector
# result = inference.predict(features, return_proba=True)
# print(f"Prediction: {result['prediction']}, Latency: {result['latency_ms']:.2f} ms")
