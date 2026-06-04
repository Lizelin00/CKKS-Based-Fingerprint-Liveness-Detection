import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
class zyDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.classes = os.listdir(root_dir)
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.samples = self._load_samples()

    def _load_samples(self):
        samples = []
        for class_name in self.classes:
            class_dir = os.path.join(self.root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            class_idx = self.class_to_idx[class_name]
            for file_name in os.listdir(class_dir):
                file_path = os.path.join(class_dir, file_name)
                samples.append((file_path, class_idx))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        file_path, class_idx = self.samples[index]
        image = Image.open(file_path).convert('RGB')
        # 在此可以对图像进行预处理，例如使用 torchvision.transforms 进行数据增强等
        original_size = image.size

        # 计算新的宽度和高度
        # 这里我们简单地选择最接近16384的最大值
        new_width = min(128, original_size[0])
        new_height = min(128, original_size[1])

        # 保持宽高比
        if new_width/new_height < original_size[0]/original_size[1]:
            new_height = int(new_width * (original_size[1] / original_size[0]))
        else:
            new_width = int(new_height * (original_size[0] / original_size[1]))

        # 调整图片大小
        image = image.resize((100, 100), Image.ANTIALIAS)

        # 转换为Tensor，并对像素值进行归一化
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize([100,100]),
            transforms.Grayscale()
        ])
        image = transform(image)

        return image, class_idx