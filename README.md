# CC3092 - Hoja de Trabajo 2: DCGAN

Implementacion de una **Deep Convolutional Generative Adversarial Network
(DCGAN)** en PyTorch para generar sprites de Pokemon. La entrega se encuentra
dentro de un unico notebook de Jupyter, mas un documento Word con las
respuestas escritas de la Task 2 y la Task 3:

- [`HT2_Task1_DCGAN.ipynb`](HT2_Task1_DCGAN.ipynb) - codigo, entrenamientos y
  visualizaciones de las Tasks 1, 2.1 y 2.2.
- [`HT2_Task2_Task3_Respuestas.docx`](HT2_Task2_Task3_Respuestas.docx) -
  respuestas de las Tasks 2.1(a-c), 2.2(a-b) y el ensayo de investigacion de
  la Task 3.

## Contenido de la Task 1 (Entrega Parcial)

- **Task 1.1 - Arquitectura:** generador y discriminador con las cinco capas
  convolucionales, canales, normalizaciones y activaciones solicitadas.
- **Task 1.2 - Entrenamiento alternado:** `BCELoss`, Adam con
  `lr=2e-4`, `betas=(0.5, 0.999)`, `.detach()` durante el paso de D y un
  batch de ruido nuevo durante el paso de G.
- **Task 1.3 - Visualizaciones:** grilla final 4x4 en RGB `[0, 255]`, grillas
  de evolucion por epoca y curvas de `loss_G` y `loss_D` con la epoca donde
  ambas perdidas son mas cercanas.

## Contenido de la Task 2 (Entrega Final)

- **Task 2.1 - Modo colapso inducido:** el mismo loop de la Task 1.2, pero
  con 5 pasos de D por cada paso de G durante 20 epocas. Se muestra
  visualmente el colapso (grilla generada vs. sprites reales) y se mide la
  diversidad por epoca. Las respuestas (a) matematica del gradiente,
  (b) valor de D*(x) y (c) una modificacion al loop estan en el `.docx`.
- **Task 2.2 - Estimacion de JSD:** a partir de `loss_G`/`loss_D` reales de
  la Task 1.2 se calcula `JSD_hat = (V(D,G) + log4) / 2` por epoca y se
  grafica su evolucion. Las respuestas (a) sesgo del supuesto `D=D*` y
  (b) valor esperado en convergencia estan en el `.docx`.
- **Task 3 - Investigacion:** ensayo de 400-600 palabras sobre el paper
  *Wasserstein GAN* (Arjovsky, Chintala y Bottou, ICML 2017), conectado con
  lo observado experimentalmente en la Task 2.1. Esta en el `.docx`.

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
data/pokemon/                    898 sprites preparados
outputs/task1/history.csv        Perdidas por epoca (Task 1.2)
outputs/task1/epoch_grids/       Una grilla 4x4 por epoca
outputs/task1/final_grid.png     Grilla final
outputs/task1/loss_curves.png    Curvas de perdida
outputs/task1/checkpoint_latest.pt
outputs/task1/summary.json
outputs/task2/history.csv        Perdidas, D(x), D(G(z)) y |grad_G| por epoca (Task 2.1)
outputs/task2/epoch_grids/       Grilla 4x4 por epoca (5:1)
outputs/task2/final_grid.png     Grilla final con modo colapso
outputs/task2/collapse_vs_real.png  Comparacion visual real vs. colapso
outputs/task2/diversity_curve.png   Diversidad por epoca vs. sprites reales
outputs/task2/jsd_curve.png      JSD_hat estimado por epoca (Task 2.2)
outputs/task2/checkpoint_latest.pt
outputs/task2/summary.json
```

Las visualizaciones y resultados de las corridas realizadas (Task 1 con GPU,
Task 2 con CPU) tambien están incrustados en el notebook, por lo que pueden
revisarse sin volver a entrenar.
