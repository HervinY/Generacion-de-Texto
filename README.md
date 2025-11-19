# Generación de Texto con Redes Neuronales

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HervinY/Generacion-de-Texto/blob/main/MakeMore_19_NOV_2025.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.0+-ee4c2c.svg)](https://pytorch.org/)

Implementación educativa de un **modelo de lenguaje neuronal basado en MLPs** (Perceptrón Multicapa) para la generación de nombres propios. Este proyecto es un taller práctico que sigue el enfoque del paper seminal de Bengio et al. (2003) y está basado en el proyecto [makemore](https://github.com/karpathy/makemore) de Andrej Karpathy.

---

## Tabla de Contenidos

- [Descripción](#descripción)
- [Fundamentos Teóricos](#fundamentos-teóricos)
- [Arquitectura del Modelo](#arquitectura-del-modelo)
- [Características Principales](#características-principales)
- [Instalación y Uso](#instalación-y-uso)
- [Dataset](#dataset)
- [Hiperparámetros](#hiperparámetros)
- [Resultados](#resultados)
- [Ejemplos de Generación](#ejemplos-de-generación)
- [Estructura del Proyecto](#estructura-del-proyecto)
- [Referencias](#referencias)
- [Créditos](#créditos)
- [Licencia](#licencia)

---

## Descripción

Este proyecto implementa desde cero un modelo de lenguaje a nivel de caracteres utilizando PyTorch. El objetivo es generar nombres propios que suenen naturales, aprendiendo los patrones estadísticos de un corpus de 32,033 nombres en inglés.

### Objetivos Educativos

1. **Comprender los fundamentos**: Construir una red neuronal sin usar módulos de alto nivel (`nn.Module`)
2. **Implementar el paper de Bengio**: Aplicar las representaciones distribuidas de palabras
3. **Experimentar con hiperparámetros**: Explorar learning rate, batch size y arquitectura
4. **Generar texto**: Crear un sistema funcional de generación de nombres

---

## Fundamentos Teóricos

### El Problema: Maldición de la Dimensionalidad

Los modelos de lenguaje tradicionales basados en n-gramas enfrentan un problema fundamental: con un vocabulario de 100,000 palabras, existen aproximadamente 10^50 combinaciones posibles de 10 palabras. Es imposible observar suficientes ejemplos para estimar probabilidades confiables.

### La Solución: Representaciones Distribuidas

El paper de Bengio et al. (2003) propone tres ideas clave:

1. **Word Embeddings**: Asociar cada símbolo a un vector denso en ℝ^m
2. **Función de Probabilidad**: Expresar P(próximo símbolo | contexto) como función de los embeddings
3. **Aprendizaje Conjunto**: Entrenar simultáneamente los embeddings y la función de probabilidad

**Intuición**: Si "dog" y "cat" tienen embeddings similares, el modelo generaliza automáticamente de "The cat is walking" a "A dog is running".

---

## Arquitectura del Modelo

```
┌─────────────────┐
│   Entrada       │  Índices de caracteres [w_{t-3}, w_{t-2}, w_{t-1}]
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Embeddings C   │  Matriz 27 × n_embd (lookup table)
│   (27 × 2)      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Concatenación  │  Vector de dimensión: block_size × n_embd = 6
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Capa Oculta    │  W1: 6 × 200, b1: 200
│  + tanh         │  Activación no-lineal
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Capa Output    │  W2: 200 × 27, b2: 27
│  (logits)       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Cross-Entropy  │  Softmax implícito + pérdida
│     Loss        │
└─────────────────┘
```

### Parámetros del Modelo

| Componente | Dimensión | Parámetros |
|------------|-----------|------------|
| Embeddings C | 27 × 2 | 54 |
| Pesos W1 | 6 × 200 | 1,200 |
| Bias b1 | 200 | 200 |
| Pesos W2 | 200 × 27 | 5,400 |
| Bias b2 | 27 | 27 |
| **Total** | - | **6,881** |

---

## Características Principales

### 1. Construcción Manual desde Cero
- Sin usar `torch.nn.Module` ni optimizadores predefinidos
- Implementación explícita de forward pass, backward pass y actualización de parámetros
- Ideal para entender los fundamentos del deep learning

### 2. Experimentos de Hiperparámetros

**Búsqueda de Learning Rate**
- Barrido logarítmico de 10^-3 a 10^0
- Visualización de la curva loss vs. learning rate
- Identificación de la zona óptima

**Análisis de Batch Size**
- Comparación entre 32, 256 y 2048
- Trade-off entre estabilidad y velocidad de convergencia

### 3. Generación con Restricciones
```python
generate_name(start_with='e')      # Nombres que empiezan con 'e'
generate_name(contain='y')          # Nombres que contienen 'y'
```

### 4. Visualización de Embeddings
- Representación 2D del espacio de embeddings
- Observación de clusters de caracteres similares

---

## Instalación y Uso

### Opción 1: Google Colab (Recomendado)

Haz clic en el badge "Open in Colab" arriba o accede directamente:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HervinY/Generacion-de-Texto/blob/main/MakeMore_19_NOV_2025.ipynb)

### Opción 2: Ejecución Local

```bash
# Clonar el repositorio
git clone https://github.com/HervinY/Generacion-de-Texto.git
cd Generacion-de-Texto

# Instalar dependencias
pip install torch matplotlib pandas seaborn

# Abrir el notebook
jupyter notebook MakeMore_19_NOV_2025.ipynb
```

### Dependencias

```python
torch              # Operaciones de tensores y autograd
torch.nn.functional # Funciones como cross_entropy
matplotlib.pyplot   # Visualizaciones
pandas             # Manipulación de datos
seaborn            # Estilos de gráficas
random             # Aleatorización
time               # Cronometraje
```

---

## Dataset

### Dataset Principal: Nombres en Inglés

- **Fuente**: [names.txt de makemore](https://github.com/karpathy/makemore/blob/master/names.txt)
- **Origen**: Social Security Administration (SSA) de EE.UU.
- **Cantidad**: 32,033 nombres
- **Vocabulario**: 26 letras (a-z) + 1 token especial (.)
- **División**:
  - Entrenamiento: 80% (182,625 ejemplos)
  - Validación: 10% (22,655 ejemplos)
  - Test: 10% (22,866 ejemplos)

### Construcción del Dataset

El dataset se construye usando ventanas deslizantes con `block_size=3`:

```
Nombre: "emma"

[., ., .] → e
[., ., e] → m
[., e, m] → m
[e, m, m] → a
[m, m, a] → .
```

### Dataset Secundario: Nombres en Español (WIP)

- **Cantidad**: 48,686 nombres
- **Características**: Incluye espacios y nombres compuestos
- **Estado**: En desarrollo

---

## Hiperparámetros

| Parámetro | Valor | Descripción |
|-----------|-------|-------------|
| `n_embd` | 2 | Dimensionalidad de embeddings |
| `n_hidden` | 200 | Neuronas en capa oculta |
| `block_size` | 3 | Tamaño del contexto (trigrama) |
| `batch_size` | 32 | Ejemplos por actualización |
| `learning_rate` | 0.06 → 0.01 | Tasa de aprendizaje con decay |
| `max_steps` | 50,000 | Iteraciones de entrenamiento |

### Learning Rate Schedule

```
Pasos 0 - 30,000:     lr = 0.06
Pasos 30,000 - 50,000: lr = 0.01
```

### Inicialización de Pesos

Se utiliza inicialización Kaiming modificada para la capa oculta:

```python
W1 = torch.randn((n_input, n_hidden)) * (5/3) / (n_input ** 0.5)
```

---

## Resultados

### Evolución del Entrenamiento

```
Paso 0:      Loss = 3.2922
Paso 10,000: Loss = 1.9121
Paso 20,000: Loss = 2.6329
Paso 30,000: Loss = 2.0707
Paso 50,000: Loss = 2.3046
```

### Evaluación Final

| Dataset | Loss |
|---------|------|
| Train | 2.2186 |
| Validation | 2.2321 |
| Test | 2.2285 |

**Observación**: La diferencia mínima entre train y validation indica buena generalización sin overfitting severo.

### Comparación con Baseline

Para un modelo completamente aleatorio con 27 clases:
- Loss esperado: -ln(1/27) ≈ 3.296

El modelo entrenado logra un loss de ~2.22, lo que representa una mejora significativa sobre la predicción aleatoria.

---

## Ejemplos de Generación

### Nombres Generados Aleatoriamente

```
saia
kah
carm
mira
lei
```

### Nombres con Restricción de Inicio

```python
generate_name(start_with='e')
```
```
ellattina
emonnlie
emmaly
```

### Nombres con Restricción de Contenido

```python
generate_name(contain='y')
```
```
jamyra
bryanniel
kayden
```

---

## Estructura del Proyecto

```
Generacion-de-Texto/
├── README.md                      # Este archivo
├── LICENSE                        # Licencia MIT
├── MakeMore_19_NOV_2025.ipynb     # Notebook principal
└── bengio03a.pdf                  # Paper de referencia (Bengio et al. 2003)
```

### Contenido del Notebook

1. **Introducción y Créditos**: Contexto del proyecto
2. **Imports y Descarga de Datos**: Configuración inicial
3. **Preparación del Vocabulario**: Mapeos stoi/itos
4. **Construcción del Dataset**: Ventanas deslizantes
5. **Arquitectura del Modelo**: Definición de parámetros
6. **Experimentos**: Learning rate y batch size
7. **Entrenamiento Principal**: 50,000 pasos
8. **Evaluación**: Métricas en train/val/test
9. **Visualización**: Embeddings 2D
10. **Playground**: Generación interactiva
11. **Desafío**: Extensión a español (WIP)

---

## Referencias

### Papers Académicos

1. **Bengio, Y., Ducharme, R., Vincent, P., & Jauvin, C. (2003)**. A Neural Probabilistic Language Model. *Journal of Machine Learning Research*, 3, 1137-1155. [PDF incluido en el repositorio]

2. **Karpathy, A. (2022)**. makemore: make more things. [GitHub Repository](https://github.com/karpathy/makemore)

### Recursos Adicionales

- [Lecture: Building makemore](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) - Serie de videos de Andrej Karpathy
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [The Unreasonable Effectiveness of Recurrent Neural Networks](http://karpathy.github.io/2015/05/21/rnn-effectiveness/) - Blog post de Karpathy

---

## Créditos

### Autor del Taller
- **Hervin Y.** - Instructor y desarrollador

### Revisor
- **Prof. David Angulo**

### Inspiración y Base
- **Andrej Karpathy** - Proyecto [makemore](https://github.com/karpathy/makemore)
- Anteriormente: Director de AI en Tesla, investigador en OpenAI

### Fundamentos Teóricos
- **Yoshua Bengio** - Paper "A Neural Probabilistic Language Model" (2003)
- Premio Turing 2018 por sus contribuciones al deep learning

---

## Licencia

Este proyecto está licenciado bajo la Licencia MIT - ver el archivo [LICENSE](LICENSE) para más detalles.

```
MIT License

Copyright (c) 2025 Hervin Y.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Contribuciones

Las contribuciones son bienvenidas. Por favor:

1. Haz fork del repositorio
2. Crea una rama para tu feature (`git checkout -b feature/nueva-funcionalidad`)
3. Haz commit de tus cambios (`git commit -am 'Agrega nueva funcionalidad'`)
4. Push a la rama (`git push origin feature/nueva-funcionalidad`)
5. Abre un Pull Request

### Ideas para Contribuir

- [ ] Completar la sección de nombres en español
- [ ] Implementar arquitecturas adicionales (RNN, LSTM, Transformer)
- [ ] Agregar más experimentos de hiperparámetros
- [ ] Crear visualizaciones interactivas
- [ ] Añadir tests unitarios

---

<p align="center">
  Hecho con PyTorch y entusiasmo por la enseñanza de ML
</p>
