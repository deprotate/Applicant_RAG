import torch
import sys

print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.__version__}")
print("-" * 30)

# 1. Проверка доступности CUDA
cuda_available = torch.cuda.is_available()
print(f"CUDA is available: {cuda_available}")

if cuda_available:
    device_count = torch.cuda.device_count()
    print(f"GPU Count: {device_count}")

    for i in range(device_count):
        print(f"Device {i}: {torch.cuda.get_device_name(i)}")
        # Проверяем возможности карты
        props = torch.cuda.get_device_properties(i)
        print(f"   Memory: {props.total_memory / 1024**3:.2f} GB")
        print(f"   Multi-processor count: {props.multi_processor_count}")

    # Проверка текущего устройства
    current_device = torch.cuda.current_device()
    print(f"\nCurrent default device index: {current_device}")
    print(f"Current default device name: {torch.cuda.get_device_name(current_device)}")
else:
    print("\n❌ PyTorch не видит видеокарту.")
    print("Возможные причины:")
    print("1. Установлен PyTorch для CPU (см. версию выше, если там есть '+cpu').")
    print("2. Не установлены драйверы NVIDIA.")
    print("3. Конфликт версий CUDA.")
