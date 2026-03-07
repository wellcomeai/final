from aiogram.fsm.state import State, StatesGroup


class OrderStates(StatesGroup):
    waiting_category = State()
    waiting_name = State()
    waiting_message = State()
    waiting_phone = State()
    confirm = State()
