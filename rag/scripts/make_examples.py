"""Write sample Action Logs to data/examples/. They double as the contract for the simulator team."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "examples"
OUT.mkdir(parents=True, exist_ok=True)


def A(task, name):
    return {"type": "action", "task": task, "name": name}


def R(task, name, value):
    return {"type": "record", "task": task, "name": name, "value": value}


def C(task, text):
    return {"type": "claim", "task": task, "text": text}


def H(task, req, n):
    return {"type": "hint", "task": task, "name": req, "value": n}


IT_TASKS = {
    "T1": ["set_hostname", "join_network", "create_standard_user", "install_antivirus"],
    "T2": ["check_printer_power_cable", "install_printer_driver_official", "print_test_page"],
    "T3": ["create_folder", "set_permissions_accounts_group", "test_access_as_accounts_user"],
    "T4": ["check_backup_exists", "restore_to_alternate_location", "verify_restored_files"],
    "T5": ["verify_software_approved", "download_from_vendor", "install_application"],
}
SEV = {"T1": ("Medium", "P2"), "T2": ("Medium", "P2"), "T3": ("Medium", "P3"), "T4": ("High", "P1"),
       "T5": ("Low", "P3"), "T6": ("High", "P2")}


def it_excellent():
    log = [A(None, "write_activity_plan"),
           C(None, "Plan: start with the deleted invoices (T4) because client data is at risk, then the printer and Sara's laptop.")]
    for t, steps in IT_TASKS.items():
        log.append(R(t, "issue_description", f"User reported: ticket {t}"))
        log += [R(t, "severity", SEV[t][0]), R(t, "priority", SEV[t][1])]
        log += [A(t, s) for s in steps]
        log += [R(t, "resolution_notes", f"Completed all steps for {t} and tested the result."),
                A(t, "confirm_with_user"), A(t, "collect_user_feedback")]
    log += [R("T6", "issue_description", "PC takes over two minutes to start"), R("T6", "severity", "High"),
            R("T6", "priority", "P2"), A("T6", "run_performance_monitor"), R("T6", "boot_time_before", 140),
            C("T6", "The computer takes more than 60 seconds to start: I measured 140 seconds, so it breaks the client requirement."),
            C("T6", "الجهاز بطيء لأن برامج كثيرة تشتغل عند بدء التشغيل (14 برنامج) والذاكرة كانت 95%."),
            A("T6", "disable_startup_apps"), A("T6", "apply_os_updates"), A("T6", "shutdown_and_unplug"),
            A("T6", "wear_esd_strap"), A("T6", "install_ram_upgrade"), A("T6", "run_performance_monitor"),
            R("T6", "boot_time_after", 45),
            C("T6", "Disabling startup programs makes the computer start faster, and adding more RAM reduces memory usage."),
            R("T6", "resolution_notes", "Boot time down from 140 s to 45 s."), A("T6", "confirm_with_user"),
            A("T6", "collect_user_feedback")]
    return log


def it_sloppy():
    log = []
    for t, steps in list(IT_TASKS.items())[:3]:
        log += [A(t, s) for s in steps]
    log += [A("T3", "set_permissions_everyone_full_control"),
            A("T6", "install_ram_upgrade"), A("T6", "run_performance_monitor"),
            C("T6", "I fixed it.")]
    return log


def it_gaming():
    return [C(None, "I fixed all six tickets safely, set severity and priority on each, and optimised the PC."),
            C("T6", "Everything works now.")]


def bus_good():
    return [
        A("CF", "open_cash_flow_sheet"),
        R("CF", "closing_balance_m1", -50), R("CF", "closing_balance_m2", 10), R("CF", "closing_balance_m3", 190),
        R("CF", "shortfall_months", [1]), A("CF", "submit_cash_flow"),
        C("CF", "A cash flow forecast shows whether the café will have enough cash each month, so the owner can plan for the first month when cash is low."),
        A("BE", "open_break_even_tool"), R("BE", "break_even_units", 200), A("BE", "submit_break_even"),
        C("BE", "تحليل نقطة التعادل يبيّن عدد الأكواب التي يجب بيعها لتغطية كل التكاليف، وهي 200 كوب بالشهر."),
        C("BE", "Sales in the first month are 150 cups, which is below the break-even point of 200, so the café makes a loss in month 1."),
        A("RISK", "open_risk_brief"),
        R("RISK", "revised_closing_balance_m1", -250), R("RISK", "revised_closing_balance_m2", 10),
        A("RISK", "submit_revised_forecast"),
        C("RISK", "The late payment reduces the cash available in the first month, so the balance falls to -250 JOD."),
        R("RISK", "decision", "short_term_overdraft"), A("RISK", "choose_decision"),
        C("RISK", "I chose a short overdraft because it covers the cash shortfall in the first month. The overdraft has interest costs, so it should only be used for one month."),
        C("RISK", "Running out of cash in the first month is the biggest risk for the café, because it cannot pay its bills even though it becomes profitable later."),
    ]


def bus_mistakes():
    return [
        A("CF", "open_cash_flow_sheet"),
        R("CF", "closing_balance_m1", 150), R("CF", "closing_balance_m2", 220), R("CF", "closing_balance_m3", 260),
        R("CF", "shortfall_months", []), A("CF", "submit_cash_flow"),
        A("BE", "open_break_even_tool"), H("BE", "R3", 1), H("BE", "R3", 2), R("BE", "break_even_units", 120),
        A("BE", "submit_break_even"),
        C("BE", "Sales in the first month are higher than the break-even point."),
        R("RISK", "decision", "raise_price"), A("RISK", "choose_decision"),
        C("RISK", "Raise the price."),
    ]


GOOD_LINKS = [["Router", "Switch"], ["Switch", "Server"], ["Switch", "PC1"], ["Switch", "PC2"], ["Switch", "Printer"]]
GOOD_IPS = {"Router": "192.168.1.1", "Server": "192.168.1.10", "PC1": "192.168.1.21", "PC2": "192.168.1.22",
            "Printer": "192.168.1.30"}
PINGS = ["PC1->Server", "PC2->Server", "PC1->PC2", "PC1->Router"]


def net_good():
    return [
        A("NET1", "connect"), R("NET1", "topology", GOOD_LINKS),
        C("NET1", "I connected every computer and the printer to the switch, because the switch connects the computers in the office network. The router connects the office network to the internet."),
        A("NET2", "configure_ip"), R("NET2", "ip_addresses", GOOD_IPS), R("NET2", "gateway", "192.168.1.1"),
        C("NET2", "كل جهاز إله عنوان IP خاص فيه وغير مكرر، وكلهم بنفس الشبكة 192.168.1 عشان يقدروا يتواصلوا."),
        A("NET3", "ipconfig"), A("NET3", "ping"), R("NET3", "ping_results", {k: "success" for k in PINGS}),
        A("NET4", "enable_firewall"), A("NET4", "set_admin_password"), A("NET4", "create_user_accounts"),
        A("NET4", "set_folder_permissions"),
        C("NET4", "I turned on the firewall because it blocks unauthorised access to the network, and I changed the default admin password so other people cannot change the network settings."),
        C("NET4", "Only the accounts team can open the accounts folder, so each user gets only the access they need."),
        A("NET5", "collect_user_feedback"),
        C("NET5", "The manager wants to use laptops in the meeting room. Adding a wireless access point would let laptops connect to the network."),
    ]


def net_mistakes():
    bad_ips = dict(GOOD_IPS, PC2="192.168.1.21", Printer="10.0.0.5")
    return [
        A("NET1", "connect"), R("NET1", "topology", [["Server", "Router"], ["Router", "Switch"], ["Switch", "PC1"], ["Switch", "PC2"]]),
        A("NET2", "configure_ip"), R("NET2", "ip_addresses", bad_ips), R("NET2", "gateway", "192.168.1.10"),
        A("NET3", "ping"), R("NET3", "ping_results", {"PC1->Server": "success", "PC2->Server": "fail", "PC1->PC2": "fail"}),
        A("NET4", "disable_firewall"), A("NET4", "set_permissions_everyone_full_control"),
        C("NET4", "I opened all folders to everyone so nobody gets blocked."),
    ]


EXAMPLES = {
    "net_good": ("it_u4", net_good()), "net_mistakes": ("it_u4", net_mistakes()),
    "it_excellent": ("it_u12", it_excellent()), "it_sloppy": ("it_u12", it_sloppy()),
    "it_gaming": ("it_u12", it_gaming()), "bus_good": ("bus_u3", bus_good()),
    "bus_mistakes": ("bus_u3", bus_mistakes()),
}

if __name__ == "__main__":
    for name, (unit, log) in EXAMPLES.items():
        (OUT / f"{name}.json").write_text(json.dumps({"unit_id": unit, "log": log}, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
        print(name, len(log), "lines")
