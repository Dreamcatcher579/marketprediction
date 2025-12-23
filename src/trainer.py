import os
from typing import Optional

from src.model import Model


class Trainer:
    """
    Обёртка над Model: выбирает архитектуру по имени, прокидывает гиперпараметры,
    умеет загрузить/сохранить модель. Обучение/предсказание делает возвращённый Model.
    """

    def __init__(
        self,
        model_name: str,
        input_size: int,
        h: int,
        max_steps: int,
        freq: str,
        n_stacks: int = 3,
        n_blocks: int = 1,
        model_path: Optional[str] = None,
        overwrite: bool = True,
    ):
        self.model_name = model_name.lower()
        self.input_size = input_size
        self.h = h
        self.max_steps = max_steps
        self.freq = freq
        self.n_stacks = n_stacks
        self.n_blocks = n_blocks
        self.model_path = model_path
        self.overwrite = overwrite

    def _build_model(self) -> Model:
        if self.model_name == "nhits":
            return Model(
                model_name="nhits",
                input_size=self.input_size,
                h=self.h,
                max_steps=self.max_steps,
                freq=self.freq,
                n_stacks=self.n_stacks,
                n_blocks=self.n_blocks,
            )
        raise ValueError(f"Unsupported model: {self.model_name}")

    def get_model(self) -> Model:
        """Вернуть готовый объект Model: загрузить, если можно, иначе создать новый."""
        if self.model_path and os.path.exists(os.path.join(self.model_path, "model_params.json")):
            if not self.overwrite:
                print(f"\n>>> Loading model from {self.model_path} <<<")
                return Model.load(self.model_path)
            else:
                print(f"\n>>> overwrite=True, ignoring existing model and re-initializing <<<")
        return self._build_model()

    def save_model(self, model: Model):
        """Сохранить модель по model_path, если путь задан."""
        if not self.model_path:
            raise ValueError("model_path is not set for saving the model")
        model.save(self.model_path)

