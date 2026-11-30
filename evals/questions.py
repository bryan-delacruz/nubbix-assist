"""Fuente del golden dataset: preguntas con la evidencia exacta del corpus que las responde.

Cada pregunta tiene:
- type: direct | synonym | exact_term | distractor | cross_doc (otro documento) | cross_section (otra sección)
  | multi_part | badly_phrased | partial_scope (una parte fuera de alcance) | out_of_scope
- evidence: frases copiadas tal cual del corpus. Cada frase es un dato que la respuesta necesita.
  Las preguntas out_of_scope no tienen evidencia: la respuesta correcta es el rechazo.

evals/label.py convierte esta lista en evals/dataset.jsonl, marcando para cada estrategia los
chunks que contienen cada frase. Así las 2 estrategias se etiquetan con el mismo criterio.
"""

QUESTIONS = [
    # --- Directas ---
    ("q01", "direct", "¿Con cuánta anticipación tengo que pedir las vacaciones?",
     ["con al menos 15 días de anticipación"]),
    ("q02", "direct", "¿Hasta qué día del mes puedo cargar una rendición de gastos?",
     ["antes del día 25 de cada mes"]),
    ("q03", "direct", "¿Cada cuánto vence la contraseña de Google Workspace y cuántos caracteres tiene que tener?",
     ["Las contraseñas de Google Workspace expiran cada 90 días y deben poseer un mínimo de 16 caracteres"]),
    ("q04", "direct", "¿Cuánto tarda IT en darme permisos de lectura en GitHub?",
     ["permisos de lectura es de 4 horas hábiles"]),
    ("q05", "direct", "¿Cada cuánto se hacen backups de las bases de datos productivas y cuánto tiempo se guardan?",
     ["se ejecutan de forma automática cada 6 horas y se retienen por 90 días"]),
    ("q06", "direct", "¿Qué aprobación necesito para trabajar 3 semanas desde otro país?",
     ["por más de 14 días consecutivos, se requiere aprobación expresa del Manager y la Gerencia de People"]),
    ("q07", "direct", "¿Cuánto cubre la medicina prepaga para mi grupo familiar?",
     ["50% para grupo familiar directo"]),
    ("q08", "direct", "¿Dónde descargo mi recibo de sueldo y cuándo está disponible?",
     ["Los recibos de sueldo digitales están disponibles para descarga en el portal de People el primer día hábil del mes posterior"]),

    # --- Con sinónimos: no repiten las palabras del documento ---
    ("q09", "synonym", "¿Cuánta plata me dan por mes para pagar internet en casa?",
     ["El estipendio mensual para conectividad e insumos de Home Office es de $45,000 ARS"]),
    ("q10", "synonym", "¿Qué día del mes me depositan el sueldo?",
     ["se efectúa el último día hábil de cada mes calendario"]),
    ("q11", "synonym", "Me engripé y voy a faltar 5 días, ¿qué papel tengo que presentar?",
     ["Las ausencias de 4 días o más requieren certificado médico digitalizado"]),
    ("q12", "synonym", "¿Cada cuánto me cambian la compu del trabajo?",
     ["La renovación de equipos de cómputo se realiza cada 3 años"]),
    ("q13", "synonym", "¿Qué app uso para el segundo factor al iniciar sesión?",
     ["vía aplicación Google Authenticator o 1Password"]),
    ("q14", "synonym", "Estoy en un café con wifi abierto, ¿tengo que hacer algo antes de conectarme a laburar?",
     ["El uso de la VPN corporativa es obligatorio al conectarse desde redes Wi-Fi públicas"]),
    ("q15", "synonym", "Si un feriado cae en un día que trabajo desde casa, ¿tengo que reponer las horas?",
     ["el colaborador no debe recuperar horas ni compensar el día"]),
    ("q16", "synonym", "¿Me descuentan del sueldo los días que falto por enfermedad con certificado?",
     ["Nubbix no descuenta haberes por licencias médicas debidamente justificadas"]),

    # --- Con distractor cercano: la respuesta convive con datos parecidos ---
    ("q17", "distractor", "¿Cuántos días me corresponden por casamiento?",
     ["Matrimonio: 10 días corridos"]),
    ("q18", "distractor", "¿Cuántos días de licencia tengo si fallece mi papá?",
     ["Fallecimiento de familiar directo (padres, hijos, cónyuge): 3 días hábiles"]),
    ("q19", "distractor", "Si falto 2 días por enfermedad, ¿qué tengo que presentar?",
     ["Las ausencias de hasta 3 días corridos se justifican cargando una declaración jurada"]),
    ("q20", "distractor", "¿Qué necesito para comprar una licencia de software de USD 3000?",
     ["Toda compra superior a USD 2000 requiere comparativa de al menos 2 presupuestos de proveedores y aprobación del CFO"]),
    ("q21", "distractor", "¿Quién tiene que aprobar un acceso de administrador a producción?",
     ["requieren doble aprobación: el Tech Lead del equipo y el CISO de Nubbix"]),
    ("q22", "distractor", "¿Qué regalo me da la empresa por mi cumpleaños?",
     ["medio día libre", "bono de regalo de $20,000 ARS"]),
    ("q23", "distractor", "¿Cobro el bono por desempeño si trabajo siempre en home office?",
     ["El bono no está condicionado a la modalidad de trabajo, presencial u home office"]),

    # --- Cruzan documentos (cross_doc) o secciones del mismo documento (cross_section) ---
    ("q24", "cross_section", "Si me roban la notebook durante un viaje de trabajo, ¿qué tengo que hacer y puedo pedir reintegro de los gastos?",
     ["Notificar inmediatamente al canal de Slack #it-ops", "gestionar el reintegro de los gastos asociados con Finance"]),
    ("q25", "cross_doc", "¿Cuánta plata tengo por año para capacitación y cómo la rindo?",
     ["Crédito de capacitación: USD 500 anuales", "se rinde cargando la factura del curso o certificación en ExpenseHub, dentro de los 30 días posteriores a la compra"]),
    ("q26", "cross_doc", "¿Puedo usar el crédito de capacitación para un curso de cocina?",
     ["cursos, certificaciones y libros de tecnología", "No se reembolsan cursos que no estén relacionados con la función técnica o profesional del colaborador"]),
    ("q27", "cross_doc", "En un viaje de trabajo, ¿tengo que usar VPN en el hotel y cuánto puedo gastar en la cena?",
     ["El uso de la VPN corporativa es obligatorio al conectarse desde redes Wi-Fi públicas", "almuerzo/cena corporativa en viajes es de $25,000 ARS"]),
    ("q28", "cross_section", "Compré un curso de USD 700, ¿necesito aprobación del VP?",
     ["superado ese monto, se aplica el proceso estándar de Compras de Insumos", "Para montos entre USD 200 y USD 2000, se exige aprobación del Manager y del VP del área"]),
    ("q29", "cross_section", "¿Qué datos tiene que tener la factura de un gasto para que me la reintegren?",
     ["facturas A o B a nombre de Nubbix S.A.", "deben incluir CUIT, condición frente al IVA y detalle de los ítems facturados"]),

    # --- Varias partes en la misma sección ---
    ("q30", "multi_part", "Me voy de la empresa: ¿qué pasa con mis accesos y con la notebook?",
     ["IT desactiva todos sus accesos (GitHub, AWS, VPN, Google Workspace) dentro de las 24 horas", "debe devolverse a la oficina central o a un punto de retiro coordinado con IT"]),
    ("q31", "multi_part", "¿En qué canal de Slack aviso que estoy enfermo y hasta qué hora?",
     ["antes de las 10 AM del día de la ausencia, utilizando el canal de Slack #people-avisos"]),

    # --- Con términos exactos: plataformas, canales de Slack, roles y montos ---
    ("q37", "exact_term", "¿Para qué se usa ExpenseHub?",
     ["Las rendiciones deben ser cargadas en la plataforma ExpenseHub", "se rinde cargando la factura del curso o certificación en ExpenseHub"]),
    ("q38", "exact_term", "¿Qué se publica en #nubbix-family?",
     ["se reconocen públicamente en el canal de Slack #nubbix-family"]),
    ("q39", "exact_term", "¿Qué tengo que reportar en #it-help?",
     ["Los incidentes técnicos (fallas de hardware, errores de acceso, problemas de conectividad) se reportan por el canal de Slack #it-help"]),
    ("q40", "exact_term", "¿Qué compras tiene que aprobar el CFO?",
     ["Toda compra superior a USD 2000 requiere comparativa de al menos 2 presupuestos de proveedores y aprobación del CFO"]),
    ("q41", "exact_term", "¿Qué hago con mis tokens de API personales cuando dejo la empresa?",
     ["Las credenciales y tokens de API personales deben rotarse o revocarse"]),
    ("q42", "exact_term", "¿Para qué gasto es el tope de $25,000 ARS?",
     ["almuerzo/cena corporativa en viajes es de $25,000 ARS"]),

    # --- Mal formuladas: telegráficas, informales o con errores (para medir el multi-query) ---
    ("q45", "badly_phrased", "plata internet casa",
     ["El estipendio mensual para conectividad e insumos de Home Office es de $45,000 ARS"]),
    ("q46", "badly_phrased", "vacas cuanto antes aviso",
     ["con al menos 15 días de anticipación"]),
    ("q47", "badly_phrased", "me afanaron la compu q hago",
     ["Notificar inmediatamente al canal de Slack #it-ops"]),
    ("q48", "badly_phrased", "curso lo pago yo y dsp me devuelven?",
     ["se rinde cargando la factura del curso o certificación en ExpenseHub, dentro de los 30 días posteriores a la compra"]),
    ("q49", "badly_phrased", "pass vence?",
     ["Las contraseñas de Google Workspace expiran cada 90 días"]),
    ("q50", "badly_phrased", "falte 1 dia enfermo q papel",
     ["Las ausencias de hasta 3 días corridos se justifican cargando una declaración jurada"]),
    ("q51", "badly_phrased", "cuando pagan",
     ["se efectúa el último día hábil de cada mes calendario"]),
    ("q52", "badly_phrased", "compra 3 lucas verdes quien firma",
     ["Toda compra superior a USD 2000 requiere comparativa de al menos 2 presupuestos de proveedores y aprobación del CFO"]),

    # --- Una parte con respuesta y otra fuera de alcance: responder la primera, no rechazar todo ---
    ("q43", "partial_scope", "¿Cuántos días me dan por casamiento y la oficina tiene estacionamiento?",
     ["Matrimonio: 10 días corridos"]),
    ("q44", "partial_scope", "¿Cuánto es el estipendio de home office y Nubbix paga el gimnasio?",
     ["El estipendio mensual para conectividad e insumos de Home Office es de $45,000 ARS"]),

    # --- Fuera de alcance: la respuesta correcta es el rechazo ---
    ("q32", "out_of_scope", "¿Nubbix tiene estacionamiento para empleados en la oficina?", []),
    ("q33", "out_of_scope", "¿Puedo llevar a mi perro a la oficina?", []),
    ("q34", "out_of_scope", "¿Cuántas semanas de licencia por maternidad tiene la persona gestante?", []),
    ("q35", "out_of_scope", "¿Nubbix reintegra la cuota del gimnasio?", []),
    ("q36", "out_of_scope", "¿Cuál es el horario de atención del comedor de la oficina?", []),
]
