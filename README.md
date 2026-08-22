# CC3092 - Hoja de Trabajo 2: DCGAN

Implementacion de una **Deep Convolutional Generative Adversarial Network
(DCGAN)** en PyTorch para generar sprites de Pokemon. La entrega se encuentra
completa dentro de un unico notebook de Jupyter:

[`HT2_Task1_DCGAN.ipynb`](HT2_Task1_DCGAN.ipynb)

## Contenido de la Task 1

- **Task 1.1 - Arquitectura:** generador y discriminador con las cinco capas
  convolucionales, canales, normalizaciones y activaciones solicitadas.
- **Task 1.2 - Entrenamiento alternado:** `BCELoss`, Adam con
  `lr=2e-4`, `betas=(0.5, 0.999)`, `.detach()` durante el paso de D y un
  batch de ruido nuevo durante el paso de G.
- **Task 1.3 - Visualizaciones:** grilla final 4x4 en RGB `[0, 255]`, grillas
  de evolucion por epoca y curvas de `loss_G` y `loss_D` con la epoca donde
  ambas perdidas son mas cercanas.

## Ejecucion

1. Abrir `HT2_Task1_DCGAN.ipynb` en JupyterLab, Jupyter Notebook, VS Code o
   Google Colab.
2. Seleccionar un kernel de Python.
3. Ejecutar **Run All**.

La primera celda instala PyTorch, torchvision, matplotlib y Pillow. En la
primera ejecucion, la descarga de PyTorch CUDA puede ser grande.

El notebook posteriormente:

1. Descarga los 898 sprites desde el repositorio publico de PokeAPI.
2. Convierte las imagenes a RGB de 64x64.
3. Verifica las formas exactas de G y D.
4. Entrena la DCGAN durante 50 epocas.
5. Guarda el historial, las grillas y el checkpoint final.
6. Presenta las visualizaciones requeridas.

## Configuracion utilizada

| Parametro | Valor |
| --- | ---: |
| `Z_DIM` | 100 |
| `IMG_SIZE` | 64 |
| `IMG_CHANNELS` | 3 |
| `FEATURES_G` | 64 |
| `FEATURES_D` | 64 |
| `BATCH_SIZE` | 32 |
| `EPOCHS` | 50 |
| `LEARNING_RATE` | 0.0002 |
| `BETAS` | (0.5, 0.999) |

El entrenamiento incluido fue ejecutado con una **NVIDIA GeForce RTX 4050
Laptop GPU** mediante PyTorch `2.13.0+cu130`. La corrida de 50 epocas tomo
aproximadamente 108 segundos. El notebook selecciona CUDA automaticamente
cuando esta disponible.

## Archivos generados al ejecutar

El notebook crea localmente:

```text
data/pokemon/                 898 sprites preparados
outputs/task1/history.csv     Perdidas por epoca
outputs/task1/epoch_grids/    Una grilla 4x4 por epoca
outputs/task1/final_grid.png  Grilla final
outputs/task1/loss_curves.png Curvas de perdida
outputs/task1/checkpoint_latest.pt
outputs/task1/summary.json
```

Las visualizaciones y resultados de la corrida realizada tambien están
incrustados en el notebook, por lo que pueden revisarse sin volver a entrenar.
