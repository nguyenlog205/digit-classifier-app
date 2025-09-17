# src/dataset.py

import torch
from torch.utils.data import Dataset
from PIL import Image
import idx2numpy
import numpy as np

class LocalMNISTDataset(Dataset):
    """
    Class Dataset tùy chỉnh để đọc các file MNIST .idx-ubyte cục bộ.
    """
    def __init__(self, images_path, labels_path, transform=None):
        """
        Args:
            images_path (str): Đường dẫn đến file ảnh (.idx3-ubyte).
            labels_path (str): Đường dẫn đến file nhãn (.idx1-ubyte).
            transform (callable, optional): Các phép biến đổi sẽ được áp dụng
                                           trên ảnh.
        """
        # Dùng idx2numpy để đọc file và chuyển thành numpy array
        self.images = idx2numpy.convert_from_file(images_path)
        self.labels = idx2numpy.convert_from_file(labels_path)
        self.transform = transform

    def __len__(self):
        """
        Trả về tổng số lượng mẫu trong dataset.
        """
        return len(self.labels)

    def __getitem__(self, idx):
        """
        Lấy một mẫu dữ liệu tại vị trí idx.

        Args:
            idx (int): Chỉ số của mẫu cần lấy.

        Returns:
            tuple: (image, label) nơi label là nhãn của ảnh.
        """
        # Lấy ảnh và nhãn từ numpy array
        image = self.images[idx]
        label = int(self.labels[idx]) # Chuyển nhãn thành kiểu int

        # Chuyển numpy array (ảnh) thành đối tượng ảnh của PIL
        # để có thể áp dụng các phép biến đổi của torchvision
        image = Image.fromarray(image, mode='L')

        # Áp dụng các phép biến đổi nếu có
        if self.transform:
            image = self.transform(image)
            
        return image, label