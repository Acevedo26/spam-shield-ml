"""
generar_datos.py
================================================================================
Simulación de un buzón de correo electrónico en español con mensajes etiquetados
como SPAM (no deseado) o HAM (legítimo).

Autor : José Andrés Acevedo Fallas
Curso : Paradigmas de Programación — Caso práctico #3

¿POR QUÉ SIMULAR LOS DATOS?
--------------------------------------------------------------------------------
Los datasets públicos de spam (p. ej. SMS Spam Collection de UCI) están en
inglés y contienen mensajes SMS, no correos. Para un contexto costarricense /
latinoamericano interesa un buzón de CORREO en ESPAÑOL. Como no existe un
corpus público equivalente, se construye uno simulado que imita las
características reales del problema:

  1. DESBALANCE DE CLASES: en un buzón real la mayoría del correo es legítimo.
     Se usa ~15 % de spam (similar al 13.4 % del dataset UCI).
  2. VARIEDAD: cada mensaje se arma combinando plantillas, sinónimos, nombres,
     montos, fechas y enlaces aleatorios, de modo que no haya dos iguales.
  3. CASOS DIFÍCILES (lo que hace realista la simulación):
       - Ham con palabras "sospechosas": promociones legítimas de tiendas
         donde el usuario es cliente ("felicidades, ganaste un 10 % de
         descuento"), avisos reales del banco, etc.
       - Spam "disfrazado": phishing con tono formal y sin palabras típicas
         de spam, ofertas de empleo falsas redactadas con cortesía.
  4. RUIDO HUMANO: errores de ortografía, MAYÚSCULAS, signos repetidos,
     palabras partidas con símbolos ("gr@tis", "pr3mio") para evadir filtros.
  5. RUIDO DE ETIQUETADO: ~1 % de etiquetas invertidas, porque en la realidad
     los usuarios también se equivocan al marcar correos como spam.

Sin estos elementos el problema sería trivial (100 % de acierto) y la
evaluación no tendría valor. El objetivo es que el modelo se enfrente a un
problema con dificultad parecida a la del mundo real.

Uso:
    python src/generar_datos.py              # genera data/correos_simulados.csv
    python src/generar_datos.py --n 8000     # tamaño personalizado
================================================================================
"""

import argparse
import os
import random

import pandas as pd

# ------------------------------------------------------------------------------
# 1. Vocabulario base para rellenar las plantillas
# ------------------------------------------------------------------------------
NOMBRES = ["María", "José", "Andrea", "Carlos", "Valeria", "Luis", "Daniela",
           "Fernando", "Sofía", "Diego", "Mariana", "Pablo", "Gabriela", "Jorge",
           "Natalia", "Esteban", "Paola", "Ricardo", "Laura", "Kevin", "Adriana",
           "Mauricio", "Fabiola", "Alonso", "Karla", "Javier", "Melissa"]
APELLIDOS = ["Rodríguez", "Vargas", "Jiménez", "Mora", "Rojas", "Solís",
             "Chaves", "Castro", "Araya", "Hernández", "Quesada", "Alvarado"]
EMPRESAS = ["Grupo Altamira", "Soluciones TICA", "Datacorp", "Logística del Valle",
            "Inversiones Pacífico", "TecnoSoft", "Consultores Asociados"]
TIENDAS = ["Librería Central", "TiendaMax", "SuperCompra", "ModaViva", "ElectroHogar"]
BANCOS = ["Banco Nacional", "Banco del Valle", "BancoUnión", "Credibanco"]
CURSOS = ["Paradigmas de Programación", "Bases de Datos", "Estructuras de Datos",
          "Ingeniería de Software", "Redes", "Cálculo II", "Estadística"]
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado"]
HORAS = ["8:00 a.m.", "9:30 a.m.", "10:00 a.m.", "1:00 p.m.", "2:30 p.m.", "4:00 p.m.", "7:00 p.m."]
PRODUCTOS = ["iPhone", "televisor 4K", "laptop", "tarjeta de regalo", "consola",
             "smartwatch", "viaje todo incluido", "auto 0 km"]
DOMINIOS_FALSOS = ["bit.ly/{c}", "promo-{c}.xyz", "secure-login-{c}.top",
                   "verificacion-{c}.click", "premios{c}.info", "tinyurl.com/{c}"]
DOMINIOS_REALES = ["www.{t}.com/mi-cuenta", "portal.universidad.ac.cr",
                   "drive.google.com/file/{c}", "teams.microsoft.com/l/{c}"]


def _codigo(n=6):
    """Código alfanumérico aleatorio (para enlaces y referencias)."""
    return "".join(random.choices("abcdefghijkmnpqrstuvwxyz23456789", k=n))


def _monto(minimo=5_000, maximo=900_000):
    """Monto en colones con formato de miles."""
    return f"₡{random.randint(minimo, maximo):,}".replace(",", ".")


def _monto_usd(minimo=50, maximo=50_000):
    return f"${random.randint(minimo, maximo):,}"


def _rellenar(texto):
    """Sustituye los marcadores {...} de una plantilla por valores aleatorios."""
    reemplazos = {
        "{nombre}": lambda: random.choice(NOMBRES),
        "{apellido}": lambda: random.choice(APELLIDOS),
        "{empresa}": lambda: random.choice(EMPRESAS),
        "{tienda}": lambda: random.choice(TIENDAS),
        "{banco}": lambda: random.choice(BANCOS),
        "{curso}": lambda: random.choice(CURSOS),
        "{dia}": lambda: random.choice(DIAS),
        "{hora}": lambda: random.choice(HORAS),
        "{producto}": lambda: random.choice(PRODUCTOS),
        "{monto}": _monto,
        "{usd}": _monto_usd,
        "{pct}": lambda: str(random.choice([5, 10, 15, 20, 25, 30, 40, 50, 70, 80, 90])),
        "{num}": lambda: str(random.randint(2, 48)),
        "{ref}": lambda: f"{random.randint(100000, 999999)}",
        "{tel}": lambda: f"{random.choice(['8', '7', '6'])}{random.randint(100, 999)}-{random.randint(1000, 9999)}",
        "{cod}": lambda: _codigo(),
        "{link_falso}": lambda: "http://" + random.choice(DOMINIOS_FALSOS).format(c=_codigo()),
        "{link_real}": lambda: "https://" + random.choice(DOMINIOS_REALES[1:]).format(c=_codigo()),
        "{link_tienda}": lambda: "https://" + DOMINIOS_REALES[0].format(
            t=random.choice(TIENDAS).lower().replace(" ", "")),
    }
    for marcador, generador in reemplazos.items():
        while marcador in texto:
            texto = texto.replace(marcador, generador(), 1)
    return texto


# ------------------------------------------------------------------------------
# 2. Plantillas de SPAM agrupadas por tipo de fraude / publicidad no deseada
#    Cada entrada: (lista de asuntos, lista de cuerpos)
# ------------------------------------------------------------------------------
SPAM = {
    "premios": (
        ["¡FELICIDADES! Usted es el GANADOR", "Ganaste un {producto}", "Reclama tu premio HOY",
         "Notificación de premio pendiente", "¡¡Has sido seleccionado!!"],
        ["Felicidades {nombre}, su dirección de correo fue seleccionada en nuestro sorteo mensual. "
         "Usted ganó un {producto}. Para reclamar su premio haga clic aquí {link_falso} antes de {num} horas.",
         "GANADOR CONFIRMADO. Ha ganado {usd} en efectivo. Solo debe pagar el envío de {monto} para "
         "recibir su premio. Responda con sus datos completos. Oferta válida por tiempo limitado.",
         "Usted es el visitante número 1.000.000. Reclame GRATIS su {producto} ingresando a {link_falso}. "
         "No pierda esta oportunidad única, el premio expira hoy.",
         "Su número de teléfono resultó ganador de {usd}. Llame ya al {tel} o escriba a {link_falso} "
         "para cobrar su premio. ¡Últimos cupos!"]),
    "phishing": (
        ["Actividad sospechosa en su cuenta", "Su cuenta será suspendida", "Verificación de seguridad requerida",
         "Aviso importante de {banco}", "Actualice sus datos bancarios"],
        ["Estimado cliente, detectamos un acceso no autorizado a su cuenta de {banco}. Para evitar el "
         "bloqueo verifique su identidad ingresando su usuario y contraseña en {link_falso}.",
         "Su cuenta será suspendida en {num} horas por falta de verificación. Confirme su clave y el PIN "
         "de su tarjeta en el siguiente enlace seguro: {link_falso}",
         "Le informamos que se realizó un cargo de {monto} a su tarjeta. Si usted no reconoce esta "
         "transacción, cancélela inmediatamente en {link_falso} con su número de tarjeta y código CVV.",
         "Por motivos de seguridad hemos limitado el acceso a su cuenta. Restablezca el acceso "
         "actualizando sus datos personales aquí: {link_falso}. Departamento de Seguridad."]),
    "productos": (
        ["Oferta EXCLUSIVA {pct}% OFF", "Baja de peso SIN dieta", "Último día de descuento",
         "Producto milagroso", "Compre 1 lleve 3 GRATIS"],
        ["Pierda {num} kilos en una semana sin dieta ni ejercicio con nuestras cápsulas naturales. "
         "Compre ahora con {pct}% de descuento y envío GRATIS: {link_falso}",
         "Réplicas de relojes de lujo a precio de fábrica. {pct}% de descuento solo hoy. "
         "Haga su pedido al WhatsApp {tel}. ¡Existencias limitadas!",
         "Medicamentos sin receta al mejor precio del mercado. Entrega discreta a todo el país. "
         "Visite {link_falso} y obtenga {pct}% OFF en su primera compra.",
         "OFERTA IMPERDIBLE: {producto} a mitad de precio. Compre ya en {link_falso}. "
         "Promoción exclusiva para usted, cupos limitados."]),
    "inversiones": (
        ["Gane {usd} desde su casa", "La inversión que los bancos no quieren que conozca",
         "Duplique su dinero en {num} días", "Oportunidad cripto única"],
        ["Invierta solo {usd} en nuestra plataforma de criptomonedas y obtenga ganancias garantizadas "
         "del {pct}% mensual. Sin riesgo. Regístrese en {link_falso}",
         "Sistema automático de trading que genera {usd} semanales. Miles de personas ya son millonarias. "
         "Únase hoy y reciba un bono de bienvenida: {link_falso}",
         "Herencia pendiente de {usd} a su nombre. Necesitamos sus datos bancarios para transferir "
         "los fondos. Responda con urgencia y de forma confidencial."]),
    "prestamos": (
        ["Préstamo aprobado sin fiador", "Crédito inmediato sin revisar CIC", "Dinero rápido HOY"],
        ["Su préstamo de {monto} ya está PRE-APROBADO. Sin fiador, sin papeleo y sin revisar historial "
         "crediticio. Solo envíe una copia de su cédula al {tel}.",
         "Necesita dinero urgente? Le prestamos hasta {monto} en 15 minutos. Pague un pequeño depósito "
         "de garantía de {monto} y reciba su dinero hoy mismo. Info: {link_falso}"]),
    "empleo_falso": (
        ["Oferta de empleo desde casa", "Trabaje 2 horas al día y gane {usd}", "Vacante disponible para usted"],
        ["Buscamos personas para trabajar desde casa. Ingresos de {usd} al mes sin experiencia. "
         "Solo debe pagar la inscripción de {monto} para recibir el material. Escriba a {link_falso}",
         "Hola {nombre}, revisamos su perfil y fue seleccionado para un puesto remoto con salario de "
         "{usd}. Para continuar el proceso complete el formulario con sus datos bancarios en {link_falso}"]),
    # Spam "disfrazado": formal, cortés, sin palabras típicas — el más difícil de detectar
    "disfrazado": (
        ["Documento compartido con usted", "Factura pendiente #{ref}", "Re: seguimiento de su solicitud",
         "Notificación de entrega", "Confirmación requerida"],
        ["Buenas tardes, le adjunto la factura #{ref} correspondiente al servicio del mes. Puede revisarla "
         "en el siguiente enlace: {link_falso}. Quedo atento a sus comentarios.",
         "Hola, se compartió un documento con usted. Para visualizarlo inicie sesión con su correo "
         "institucional y contraseña en {link_falso}. Saludos cordiales.",
         "Su paquete no pudo ser entregado por falta de pago de impuestos de {monto}. Programe una "
         "nueva entrega y cancele el monto en {link_falso}.",
         "Estimado usuario, su buzón de correo alcanzó el límite de almacenamiento. Valide su cuenta "
         "en {link_falso} para seguir recibiendo mensajes."]),
    # Cuenta comprometida: el spam llega desde el correo de un conocido, con tono casual
    "cuenta_comprometida": (
        ["Fotos del paseo", "Hola!", "Re: lo que me pediste", "Mirá esto", "Documento"],
        ["Hola {nombre}! Mirá las fotos del paseo que subí acá {link_falso} avisame si las podés abrir.",
         "Te comparto el documento que me pediste, está en {link_falso}. Saludos.",
         "Hola, ¿cómo estás? Estoy en un apuro y necesito que me prestes {monto}, te los devuelvo el "
         "{dia}. Depositame a esta cuenta y te paso el comprobante.",
         "Mae, vi esto y me acordé de vos: {link_falso} jajaja. Abrilo desde la compu."]),
}

# Peso relativo de cada tipo de spam (los más comunes en la realidad pesan más)
PESOS_SPAM = {"premios": 0.16, "phishing": 0.20, "productos": 0.15, "inversiones": 0.10,
              "prestamos": 0.07, "empleo_falso": 0.06, "disfrazado": 0.14, "cuenta_comprometida": 0.12}

# ------------------------------------------------------------------------------
# 3. Plantillas de HAM (correo legítimo)
# ------------------------------------------------------------------------------
HAM = {
    "trabajo": (
        ["Reunión de equipo {dia}", "Avance del proyecto", "Informe semanal", "Re: cambios en el cronograma",
         "Minuta de la reunión"],
        ["Hola equipo, les recuerdo que la reunión de seguimiento será el {dia} a las {hora} en la sala 2. "
         "Por favor traigan el avance de sus tareas. Saludos, {nombre}.",
         "Buenos días {nombre}, adjunto el informe semanal del proyecto con {empresa}. Revisa la sección 3 "
         "y me avisas si hay que ajustar algo antes de enviarlo al cliente.",
         "Hola, el cliente pidió mover la entrega al {dia}. ¿Podemos conversar a las {hora} para "
         "reorganizar el cronograma? Gracias.",
         "Comparto la minuta de la reunión de hoy. Quedaron {num} tareas pendientes; asigné los "
         "responsables en el documento. Cualquier duda me avisan. {nombre} {apellido}"]),
    "universidad": (
        ["Recordatorio: entrega del caso práctico", "Cambio de horario — {curso}", "Material de la clase",
         "Consulta sobre la tarea", "Grupo de estudio"],
        ["Estimados estudiantes, les recuerdo que la entrega del caso práctico de {curso} vence el {dia}. "
         "Deben subir el informe y el enlace al repositorio en el campus virtual.",
         "Profesor, tengo una consulta sobre la tarea de {curso}: ¿la gráfica debe incluir la validación "
         "cruzada o solo el resultado final? Muchas gracias. {nombre}",
         "Hola {nombre}, ¿nos reunimos el {dia} a las {hora} para estudiar para el examen de {curso}? "
         "Puedo llevar los apuntes de la semana pasada.",
         "Les comparto las diapositivas de la clase de hoy y el código de ejemplo en "
         "{link_real}. Revisen los ejercicios antes de la próxima sesión."]),
    "personal": (
        ["Cumpleaños de {nombre}", "Fotos del paseo", "¿Almuerzo el {dia}?", "Saludos", "Re: plan del fin de semana"],
        ["Hola! El {dia} celebramos el cumpleaños de {nombre} en la casa, a partir de las {hora}. "
         "Avisame si podés llegar para contar cuántos somos.",
         "Te paso las fotos del paseo del fin de semana. Quedaron muy bonitas, sobre todo las de la playa. "
         "Un abrazo, {nombre}.",
         "¿Almorzamos el {dia}? Hace rato no nos vemos. Yo puedo después de la 1, decime qué lugar te queda mejor.",
         "Mae, ya hablé con {nombre} y {nombre} para el plan del sábado. Salimos a las {hora}. "
         "Llevá algo para compartir.",
         "Te paso el video del que te hablé: https://bit.ly/{cod} está buenísimo jajaja.",
         "Hola! Ya subí las fotos de la graduación a https://tinyurl.com/{cod}, decime cuáles te gustan."]),
    "transacciones": (
        ["Confirmación de su compra #{ref}", "Su pedido fue enviado", "Comprobante de pago",
         "Estado de cuenta disponible", "Recibo electrónico"],
        ["Gracias por su compra en {tienda}. Su pedido #{ref} por {monto} fue confirmado y será "
         "entregado en {num} días hábiles. Puede consultar el estado en {link_tienda}.",
         "{banco} le informa que se acreditó una transferencia por {monto} a su cuenta terminada en "
         "{num}. Si tiene consultas llame a nuestro centro de servicio oficial.",
         "Adjuntamos el comprobante del pago de la matrícula por {monto}. Número de referencia {ref}. "
         "Conserve este correo para cualquier trámite.",
         "Su estado de cuenta del mes ya está disponible en la banca en línea. Recuerde que {banco} "
         "nunca le solicitará su clave por correo electrónico."]),
    # Ham "difícil": promociones legítimas con palabras típicas de spam
    "promo_legitima": (
        ["¡Felicidades! Ganaste un cupón", "Ofertas de la semana en {tienda}", "Descuento exclusivo para clientes",
         "Su recompensa de cliente frecuente"],
        ["Felicidades {nombre}, por tu compra reciente ganaste un cupón de {pct}% de descuento en tu "
         "próxima visita a {tienda}. El cupón ya está cargado en tu cuenta de cliente.",
         "Esta semana en {tienda}: {pct}% de descuento en artículos seleccionados. Válido en tiendas "
         "físicas y en {link_tienda}. Si no desea recibir estos correos puede darse de baja.",
         "Como cliente frecuente acumulaste {num} puntos. Puedes canjearlos por descuentos gratis en tu "
         "próxima compra desde la aplicación oficial de {tienda}.",
         "Participá en el sorteo de aniversario de {tienda}: por cada compra mayor a {monto} recibís una "
         "acción. Bases y condiciones en nuestra página oficial.",
         "Oferta de fin de mes: compre en línea y obtenga envío gratis en pedidos mayores a {monto}. "
         "Existencias limitadas. {tienda} — {link_tienda}",
         "¡Último día! {pct}% de descuento en {producto} para clientes registrados. Compre ya en la tienda "
         "oficial {link_tienda}."]),
    "notificaciones": (
        ["Nuevo inicio de sesión", "Recordatorio de cita", "Su contraseña fue cambiada", "Actualización del sistema",
         "Documento compartido con usted", "Factura electrónica #{ref}", "Notificación de entrega"],
        ["Detectamos un nuevo inicio de sesión en tu cuenta desde un equipo Windows en San José. "
         "Si fuiste tú, no necesitas hacer nada.",
         "Le recordamos su cita médica el {dia} a las {hora}. Si necesita reprogramar, comuníquese "
         "con la clínica al menos 24 horas antes.",
         "El sistema del campus virtual estará en mantenimiento el {dia} de {hora} a {hora}. "
         "Planifiquen sus entregas con anticipación.",
         "La contraseña de tu cuenta institucional fue cambiada correctamente. Si no realizaste este "
         "cambio comunícate con soporte técnico de la universidad.",
         # Legítimos que se parecen al spam "disfrazado" (obligan al modelo a fijarse en los detalles)
         "Hola, {nombre} compartió un documento con usted: Informe final {curso}. Puede abrirlo en "
         "{link_real}. Saludos cordiales.",
         "Su paquete con número de guía {ref} se encuentra en ruta y será entregado el {dia}. "
         "No es necesario realizar ningún pago adicional.",
         "Le adjunto la factura #{ref} del servicio de internet del mes, por {monto}. El pago se aplicará "
         "automáticamente a su tarjeta registrada."]),
}
PESOS_HAM = {"trabajo": 0.22, "universidad": 0.21, "personal": 0.17, "transacciones": 0.13,
             "promo_legitima": 0.11, "notificaciones": 0.16}

# Frases de cierre y saludo que se agregan al azar (añaden variedad al texto)
CIERRES_SPAM = ["", "", "¡¡ACTÚE YA!!", "No responda a este correo.", "Oferta válida hasta agotar existencias.",
                "100% garantizado.", "Haga clic ahora.", "Cupos limitados."]
CIERRES_HAM = ["", "", "Saludos.", "Gracias.", "Quedo atento.", "Feliz día.", "Un abrazo.", "Pura vida."]

# Ofuscaciones típicas que usan los spammers para evadir filtros por palabras clave
OFUSCACION = {"gratis": "gr@tis", "premio": "pr3mio", "ganador": "g4nador", "oferta": "0ferta",
              "dinero": "d1nero", "click": "cl1ck", "descuento": "de$cuento"}


def _ruido_spam(texto):
    """Ruido característico del spam: mayúsculas, signos repetidos y ofuscación."""
    if random.random() < 0.25:
        texto = texto.upper()
    if random.random() < 0.30:
        texto = texto.replace("!", "!!!").replace("¡", "¡¡")
    if random.random() < 0.20:  # palabras disfrazadas para evadir filtros por reglas
        for original, disfrazada in OFUSCACION.items():
            texto = texto.replace(original, disfrazada)
    return texto


def _ruido_humano(texto):
    """Errores de tipeo ocasionales (en ambas clases): intercambia dos letras."""
    if random.random() < 0.15 and len(texto) > 20:
        palabras = texto.split()
        i = random.randrange(len(palabras))
        p = palabras[i]
        if len(p) > 3:
            j = random.randrange(len(p) - 1)
            palabras[i] = p[:j] + p[j + 1] + p[j] + p[j + 2:]
        texto = " ".join(palabras)
    return texto


# Frases neutrales que aparecen en AMBAS clases. Aumentan el vocabulario compartido:
# el modelo no puede depender de una sola palabra, debe combinar evidencias.
FRASES_NEUTRAS = ["Saludos cordiales.", "Quedo atento a su respuesta.", "Gracias por su tiempo.",
                  "Cualquier consulta me avisa.", "Adjunto la información.", "Que tenga un buen día.",
                  "Por favor revise el enlace.", "Le escribo por el tema de su cuenta.",
                  "Es importante que lo revise hoy.", "Recuerde confirmar antes del {dia}.",
                  "Gracias por confiar en nosotros.", "Disculpe la molestia."]


# Líneas cortas que un atacante agrega a un mensaje legítimo robado
SEÑUELOS = ["Mirá esto: {link_falso}", "Abrí este enlace: {link_falso}", "Ahí te dejo el archivo {link_falso}",
            "Confirmá acá: {link_falso}"]


def _mezclar_oraciones(cuerpos):
    """
    Toma un cuerpo base y, con cierta probabilidad, le agrega una oración de otro
    cuerpo de la misma categoría o una frase neutral. Así los mensajes no son
    copias de una plantilla fija y el vocabulario de las clases se superpone.
    """
    base = random.choice(cuerpos)
    if random.random() < 0.45:
        otra = random.choice(cuerpos).split(". ")
        base = base + " " + random.choice(otra).strip().rstrip(".") + "."
    if random.random() < 0.40:
        base = base + " " + random.choice(FRASES_NEUTRAS)
    if random.random() < 0.20:
        base = random.choice(FRASES_NEUTRAS) + " " + base
    return base


def _omitir_palabras(texto, p=0.08):
    """Elimina al azar ~8 % de las palabras: simula redacciones distintas del mismo mensaje."""
    return " ".join(w for w in texto.split() if random.random() > p)


def _generar(categorias, pesos, es_spam):
    """Construye un correo: asunto + cuerpo + cierre, con ruido."""
    cat = random.choices(list(pesos), weights=list(pesos.values()))[0]
    asuntos, cuerpos = categorias[cat]
    asunto = _rellenar(random.choice(asuntos))
    plantilla = _omitir_palabras(_mezclar_oraciones(cuerpos))
    # Cuenta comprometida: el atacante reutiliza un mensaje personal REAL y solo
    # agrega una línea corta con el enlace. Son los casos más difíciles del dataset.
    if cat == "cuenta_comprometida" and random.random() < 0.50:
        plantilla = random.choice(HAM["personal"][1]) + " " + random.choice(SEÑUELOS)
    # Los atacantes más hábiles alojan el engaño en servicios legítimos (Google Drive,
    # formularios, etc.). En el spam "disfrazado" y de cuenta comprometida, el 40 %
    # de las veces el enlace luce legítimo: el modelo debe apoyarse en el resto del texto.
    if cat in ("disfrazado", "cuenta_comprometida") and random.random() < 0.40:
        plantilla = plantilla.replace("{link_falso}", "{link_real}")
    cuerpo = _rellenar(plantilla)
    cierre = random.choice(CIERRES_SPAM if es_spam else CIERRES_HAM)
    texto = f"{asunto}. {cuerpo} {cierre}".strip()
    if es_spam:
        texto = _ruido_spam(texto)
    return _ruido_humano(texto), cat


def generar_dataset(n=5400, prop_spam=0.15, ruido_etiquetas=0.01, semilla=42):
    """
    Genera el DataFrame simulado.

    Parámetros
    ----------
    n : int               número total de correos
    prop_spam : float     proporción de spam (desbalance realista)
    ruido_etiquetas : float  proporción de etiquetas invertidas (error humano)
    semilla : int         semilla para que el dataset sea reproducible

    Devuelve un DataFrame con columnas: label (ham/spam), message, categoria y
    etiqueta_invertida (marca de control para el análisis de errores).
    """
    random.seed(semilla)
    n_spam = int(n * prop_spam)
    filas = []
    for i in range(n):
        es_spam = i < n_spam
        texto, cat = _generar(SPAM if es_spam else HAM, PESOS_SPAM if es_spam else PESOS_HAM, es_spam)
        etiqueta = "spam" if es_spam else "ham"
        # Ruido de etiquetado: un usuario marcó mal el correo. La columna
        # "etiqueta_invertida" NO se usa para entrenar; solo sirve para analizar errores.
        invertida = random.random() < ruido_etiquetas
        if invertida:
            etiqueta = "ham" if es_spam else "spam"
        filas.append({"label": etiqueta, "message": texto, "categoria": cat,
                      "etiqueta_invertida": invertida})
    df = pd.DataFrame(filas).sample(frac=1, random_state=semilla).reset_index(drop=True)
    # Se eliminan duplicados exactos: en un buzón real no aportan información nueva
    # y, si quedaran a ambos lados del split train/test, inflarían las métricas.
    return df.drop_duplicates(subset="message").reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Genera correos simulados spam/ham en español")
    parser.add_argument("--n", type=int, default=5400)
    parser.add_argument("--salida", default="data/correos_simulados.csv")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.salida), exist_ok=True)
    datos = generar_dataset(n=args.n)
    datos.to_csv(args.salida, index=False, encoding="utf-8")
    print(f"Dataset generado: {args.salida}")
    print(f"Total de correos únicos: {len(datos)}")
    print(datos["label"].value_counts())
