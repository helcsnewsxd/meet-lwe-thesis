# Meet-LWE para espacios de claves ternarios

Este repositorio reúne el código, los datos experimentales y la documentación
académica de una tesis de grado en Ciencias de la Computación de la Facultad de
Matemática, Astronomía, Física y Computación (FaMAF), Universidad Nacional de
Córdoba. El trabajo implementa y estudia ataques combinatorios contra instancias
de **Learning With Errors (LWE)** cuyo secreto pertenece al espacio ternario
\($\{-1,0,1\}^n$\), con foco en el algoritmo **Meet-LWE** y su comparación con
los ataques de Odlyzko y Howgrave-Graham.

La implementación de referencia en Python facilita la experimentación y
validación; la implementación en C++ está orientada al rendimiento y a
experimentos de mayor escala. La tesis desarrolla el contexto matemático, las
ideas de los algoritmos, sus costos teóricos y los resultados experimentales.

## Contenido del repositorio

| Directorio o archivo                                                                                                                                                       | Contenido y propósito                                                                                                                                                                                                                              |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`cpp/`](cpp/)                                                                                                                                                             | Biblioteca y programas ejecutables en C++23 para los ataques, utilidades, pruebas, documentación y scripts de medición. Consultar [`cpp/README.md`](cpp/README.md) y [`cpp/BUILDING.md`](cpp/BUILDING.md) para instrucciones de compilación y uso. |
| [`python/`](python/)                                                                                                                                                       | Biblioteca Python para generación y lectura de instancias, estructuras auxiliares y ataques; incluye pruebas y herramientas de medición. Ver [`python/README.md`](python/README.md).                                                               |
| [`metrics/`](metrics/)                                                                                                                                                     | Notebooks de análisis y resultados de ejecuciones, incluyendo métricas en CSV y registros de experimentos realizados en Serafín.                                                                                                                   |
| [`instances/`](instances/)                                                                                                                                                 | Espacio para almacenar instancias LWE de uso general, organizadas en casos `balanced` y `unbalanced`; incluye un archivo ZIP con instancias empaquetadas.                                                                                          |
| [`thesis/proposal/`](thesis/proposal/)                                                                                                                                     | Propuesta académica de tesis en LaTeX, su bibliografía y el PDF compilado.                                                                                                                                                                         |
| [`thesis/research/`](thesis/research/)                                                                                                                                     | Fuente LaTeX de la tesis final, capítulos, bibliografía, clase y estilos, figuras y PDF compilado.                                                                                                                                                 |
| [`thesis/cryptobib/`](thesis/cryptobib/)                                                                                                                                   | Base bibliográfica de criptografía utilizada por la tesis (archivos BibTeX y abreviaturas).                                                                                                                                                        |
| [`presentacion/`](presentacion/)                                                                                                                                           | Material de la defensa: diapositivas en PDF, recursos SVG y fuentes LaTeX auxiliares.                                                                                                                                                              |
| [`LICENSE`](LICENSE)                                                                                                                                                       | Licencia MIT del software.                                                                                                                                                                                                                         |
| [`TESIS - Implementación y análisis de Meet-LWE para espacio de claves ternario.pdf`](<TESIS - Implementación y análisis de Meet-LWE para espacio de claves ternario.pdf>) | PDF final de la tesis, disponible también en [`thesis/research/main.pdf`](thesis/research/main.pdf).                                                                                                                                                 |
| [`PRESENTACIÓN - Implementación y análisis de Meet-LWE para espacio de claves ternario.pdf`](<PRESENTACIÓN - Implementación y análisis de Meet-LWE para espacio de claves ternario.pdf>) | PDF de la presentación de defensa; también se conserva en [`presentacion/slides.pdf`](presentacion/slides.pdf).                                                                                                                                     |

## Contexto: LWE y los ataques estudiados

En LWE se publican muestras construidas a partir de una matriz y un vector
secreto, con ruido modular. El problema considerado aquí es recuperar ese
secreto a partir de los datos públicos. En la variante de interés, las
coordenadas del secreto son ternarias y su peso (cantidad de coordenadas no
nulas) puede estar sujeto a una distribución **balanceada** o **no balanceada**.
Esta estructura permite enumerar candidatos y buscar coincidencias entre partes
del espacio de claves.

El proyecto implementa y compara tres enfoques combinatorios:

- **Odlyzko**: ataque _meet-in-the-middle_ de referencia, que separa el espacio
  de búsqueda y busca colisiones entre las contribuciones de ambas mitades.
- **Howgrave-Graham**: estrategia combinatoria que organiza búsquedas y
  colisiones mediante diccionarios paralelos.
- **Meet-LWE**: algoritmo estudiado en la tesis, que explota la estructura del
  problema para mejorar el enfoque directo de Odlyzko en este espacio de claves.

Las implementaciones pueden usar filtros de Bloom para reducir consultas
costosas y, según el algoritmo, estimaciones o parámetros de probabilidad de
colisión. Los resultados deben interpretarse dentro de los parámetros y las
instancias concretas evaluadas: el repositorio es un proyecto de investigación y
no un paquete criptográfico de uso productivo.

## Organización de las implementaciones

### C++: `cpp/`

El subproyecto C++ contiene la biblioteca `lwe` y tres aplicaciones de línea de
comandos:

- `odlyzko`: ejecuta el ataque de Odlyzko.
- `howgrave_graham`: ejecuta el ataque de Howgrave-Graham.
- `meet_lwe`: ejecuta Meet-LWE.

El código público está separado entre `include/lwe/` (interfaces y tipos),
`source/` (implementaciones), `apps/` (puntos de entrada ejecutables) y `test/`
(pruebas y pequeñas instancias de prueba). Entre sus componentes compartidos hay
representaciones de vectores binarios y ternarios, operaciones LWE y
matriciales, coeficientes binomiales, generación aleatoria, hashing y
diccionarios/listas para las búsquedas. La implementación usa C++23, OpenMP y
dependencias administradas con vcpkg. También hay configuración CMake, presets,
workflows de CI, configuración de Doxygen y scripts para ejecutar mediciones o
enviar trabajos a SLURM.

La guía completa para compilar, configurar dependencias y usar los ejecutables
está en [`cpp/README.md`](cpp/README.md); detalles de compilación se encuentran
en [`cpp/BUILDING.md`](cpp/BUILDING.md), y notas de desarrollo en
[`cpp/HACKING.md`](cpp/HACKING.md). Los scripts de medición están en
`cpp/utils/`.

### Python: `python/`

El paquete se encuentra en `python/src/lwe/` y sirve como implementación legible
de referencia. Sus módulos cubren:

- `lwe.py`: lectura, escritura y generación de datos e instancias LWE.
- `odlyzko.py`: implementación Python del ataque de Odlyzko.
- `binary_vector.py` y `ternary_vector.py`: representación y enumeración de
  vectores.
- `binomial.py`: utilidades para coeficientes binomiales.
- `dict_utility.py` y `hash_utility.py`: estructuras de diccionario, hashing y
  soporte para filtros.

`python/tests/` contiene las pruebas unitarias organizadas por componente.
`python/utils/instance_generator.py` genera instancias con parámetros
configurables y `python/utils/metric_data.py` ejecuta experimentos y recoge
datos; `python/utils/metric_execute.sh` automatiza su invocación. Las
dependencias y metadatos del paquete se declaran en `python/pyproject.toml`.
Según esa configuración, se requiere Python 3.14 o superior; las dependencias de
desarrollo incluyen pytest.

La guía de Python incluye ejemplos de instalación, uso, generación de instancias
y pruebas: [`python/README.md`](python/README.md).

## Datos y análisis: `instances/` y `metrics/`

Las instancias suelen organizarse por tipo de secreto y por una combinación de
dimensión, razón de peso y módulo. El generador de Python produce archivos con
datos públicos y privados y, cuando corresponde, permutaciones auxiliares. Las
pruebas C++ incluyen su propio conjunto pequeño bajo `cpp/test/lwe_instances/`,
además del archivo empaquetado `cpp/test/packed_lwe_instances.zip`. El archivo
[`instances/packed_instances.zip`](instances/packed_instances.zip) contiene
instancias empaquetadas para el repositorio.

En `metrics/` hay notebooks Jupyter para estudiar distintas partes del análisis:
`meetlwe.ipynb` compara el comportamiento de Meet-LWE, `odlyzko.ipynb` y
`howgrave.ipynb` analizan esos ataques, `theoretical_analysis.ipynb` explora
estimaciones teóricas, `algorithm_comparison.ipynb` reúne comparaciones y
`odlyzko_meetlwe_comparison.ipynb` contrasta Odlyzko con Meet-LWE, incluyendo
los casos de dimensión pequeña.
`metrics/requirements.txt` lista dependencias de ese entorno.

Los archivos de `metrics/results/serafin/` conservan resultados y resúmenes en
CSV y texto de experimentos en el clúster Serafín. Los nombres de muchos
registros indican el algoritmo, si el caso es balanceado, y los parámetros de
filtro o colisión; los archivos de texto incluyen metadatos de ejecución. Los
scripts de `cpp/utils/` y `python/utils/` permiten producir nuevas mediciones,
mientras que los notebooks permiten analizarlas y graficarlas. Las figuras
generadas e incorporadas a la tesis se encuentran en `thesis/research/assets/`.

## Tesis y propuesta: `thesis/`

La propuesta de tesis está en `thesis/proposal/` (`proposal.tex`,
`references.bib` y `proposal.pdf`). La investigación final está en
`thesis/research/`: `main.tex` integra el documento; `sections/` contiene los
capítulos; `references.bib` y `../cryptobib/` reúnen referencias; `assets/`
contiene diagramas, tablas y gráficos; `mitthesis.cls`, `style.css` y
`fontsets/` aportan formato y tipografía. El archivo `main.pdf` es una versión
compilada de la fuente.

La versión final también está disponible como
[`TESIS - Implementación y análisis de Meet-LWE para espacio de claves ternario.pdf`](<TESIS - Implementación y análisis de Meet-LWE para espacio de claves ternario.pdf>)
en la raíz del repositorio.

Los capítulos de investigación recorren la introducción y los objetivos, el
marco teórico (incluidos combinatoria, hashing y LWE), la descripción de los
algoritmos, su análisis teórico, las decisiones de implementación, los
resultados experimentales y las conclusiones. Los documentos académicos están
redactados en español; buena parte del código y de la documentación de software
está en inglés.

Los PDF son copias ya compiladas y pueden no coincidir con modificaciones
posteriores de las fuentes `.tex`. Para regenerarlos, se necesita una
distribución LaTeX compatible con las clases y paquetes utilizados; los fuentes
principales son `thesis/proposal/proposal.tex` y `thesis/research/main.tex`.

## Presentación de defensa: `presentacion/`

El PDF de la presentación está disponible en
[`PRESENTACIÓN - Implementación y análisis de Meet-LWE para espacio de claves ternario.pdf`](<PRESENTACIÓN - Implementación y análisis de Meet-LWE para espacio de claves ternario.pdf>)
y en [`presentacion/slides.pdf`](presentacion/slides.pdf). La carpeta incluye
recursos SVG y fuentes LaTeX auxiliares utilizados para preparar las diapositivas.

## Recorrido sugerido

1. Para entender el objetivo y el marco conceptual, comenzar por
   `thesis/research/sections/01-introduction.tex` y `02-background.tex`.
2. Para estudiar los algoritmos, consultar `03-high_level_description.tex`; para
   el análisis matemático y los resultados, `04-theoretical_analysis.tex` y
   `06-attack-analysis.tex`.
3. Para compilar y ejecutar los ataques optimizados, seguir
   [`cpp/README.md`](cpp/README.md).
4. Para explorar la implementación Python, la generación de instancias o las
   pruebas, seguir [`python/README.md`](python/README.md).
5. Para revisar los experimentos, inspeccionar los notebooks de `metrics/` junto
   con los registros en `metrics/results/` y las figuras en
   `thesis/research/assets/`.

## Licencia

El código está distribuido bajo la licencia MIT. Consultar [`LICENSE`](LICENSE)
para ver el texto completo. Los documentos de tesis y las referencias incluidas
pueden estar sujetos a sus propios términos y atribuciones.
