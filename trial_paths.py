import os

invalid_chars = '<>:"/\\|?*'

def check_folder_name(value, what='Name'):
    if (not value or value in ('.', '..')) or \
       value != value.strip() or \
       value.endswith('.') or \
       any(c in value for c in invalid_chars):

        raise ValueError(
            f"{what} '{value}' cannot be used as a folder name"
        )

    return value

def trial_name(participant, language):
    return f'{participant}_{language}'

def trial_dir(base, participant, language):
    check_folder_name(participant, 'Participant')
    check_folder_name(language, 'Text language')
    return os.path.join(base, participant, language)