"""Offline Argos Translate helpers with compatibility across Argos API versions."""


def _has_translation(source_language: str, target_language: str) -> bool:
    """Check installed Argos packages without relying on Language.translations.

    Recent Argos releases expose installed package metadata through
    package.get_installed_packages(); older releases can be queried through
    get_translation_from_codes().
    """
    import argostranslate.package
    import argostranslate.translate

    get_installed = getattr(argostranslate.package, "get_installed_packages", None)
    if callable(get_installed):
        try:
            return any(
                getattr(pkg, "from_code", None) == source_language
                and getattr(pkg, "to_code", None) == target_language
                for pkg in get_installed()
            )
        except Exception:
            pass

    get_translation = getattr(argostranslate.translate, "get_translation_from_codes", None)
    if callable(get_translation):
        try:
            return get_translation(source_language, target_language) is not None
        except Exception:
            return False
    return False


def ensure_language_package(source_language="en", target_language="ru", progress=None):
    import argostranslate.package

    if _has_translation(source_language, target_language):
        return False

    if progress:
        progress("Обновление каталога языковых моделей…")
    argostranslate.package.update_package_index()
    packages = argostranslate.package.get_available_packages()
    package = next(
        (p for p in packages
         if p.from_code == source_language and p.to_code == target_language),
        None,
    )
    if package is None:
        raise RuntimeError(
            f"Не найдена модель перевода {source_language} → {target_language} в каталоге Argos."
        )
    if progress:
        progress("Загрузка модели перевода EN → RU…")
    package_path = package.download()
    if progress:
        progress("Установка модели перевода…")
    argostranslate.package.install_from_path(package_path)

    if not _has_translation(source_language, target_language):
        raise RuntimeError(
            "Argos завершил установку, но модель не появилась в списке установленных. "
            "Перезапустите программу и проверьте журнал установки."
        )
    return True


def is_language_package_installed(source_language="en", target_language="ru"):
    try:
        return _has_translation(source_language, target_language)
    except Exception:
        return False


def translate_text(text, source_language="en", target_language="ru"):
    import argostranslate.translate

    if not text or not text.strip():
        raise RuntimeError("Нет текста для перевода. Сначала распознайте запись.")
    get_translation = getattr(argostranslate.translate, "get_translation_from_codes", None)
    if not callable(get_translation):
        raise RuntimeError(
            "Установленная версия Argos Translate не поддерживает get_translation_from_codes. "
            "Переустановите зависимости из Install_Dependencies.bat."
        )
    try:
        translation = get_translation(source_language, target_language)
    except Exception as exc:
        raise RuntimeError(f"Не удалось загрузить языковую пару EN → RU: {exc}") from exc
    if translation is None:
        raise RuntimeError("Модель EN → RU не установлена. Нажмите «Установить модель перевода».")
    return translation.translate(text)
