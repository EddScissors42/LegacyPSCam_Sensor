// Skalitz Tuner standalone launcher: SkalitzTuner.exe in the project root (same pattern as SkalitzStudio.exe).
// Opens tools\skalitz_tuner.py directly with windowless Python (pyw -3, then pythonw), never the Store alias.
// Rebuild with:  py LegacyPSCam_Sensor/tools/build_tuner_launcher.py
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("Skalitz Tuner")]
[assembly: AssemblyProduct("Skalitz Tuner")]
[assembly: AssemblyDescription("Skalitz Tuner - Standalone PlayStation 4 Camera Room Calibrator")]
[assembly: AssemblyFileVersion("1.0.0.0")]
[assembly: AssemblyVersion("1.0.0.0")]

static class SkalitzTunerLauncher
{
    const string Title = "Skalitz Tuner";

    [STAThread]
    static int Main(string[] args)
    {
        string baseDir = AppDomain.CurrentDomain.BaseDirectory;
        string script = Path.Combine(baseDir, "tools", "skalitz_tuner.py");
        if (!File.Exists(script))
        {
            MessageBox.Show("Could not find tools\\skalitz_tuner.py next to SkalitzTuner.exe:\n" + script,
                Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }

        string extra = "";
        foreach (string a in args)
            extra += " \"" + a.Replace("\"", "\\\"") + "\"";

        string errorLog = Path.Combine(Path.GetTempPath(), "skalitz_tuner_error.log");
        DateTime started = DateTime.Now;
        foreach (string[] candidate in PythonCandidates())
        {
            Process p;
            try
            {
                var psi = new ProcessStartInfo(candidate[0], candidate[1] + "\"" + script + "\"" + extra)
                {
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    WorkingDirectory = baseDir,
                };
                p = Process.Start(psi);
            }
            catch (Exception)
            {
                continue;
            }
            if (p == null)
                continue;
            if (p.WaitForExit(4500) && p.ExitCode != 0)
            {
                string details = "";
                if (File.Exists(errorLog) && File.GetLastWriteTime(errorLog) >= started.AddSeconds(-1))
                {
                    details = File.ReadAllText(errorLog);
                    if (details.Length > 1500)
                        details = "..." + details.Substring(details.Length - 1500);
                }
                MessageBox.Show("Skalitz Tuner closed while starting (exit code " + p.ExitCode + ").\n\n" +
                    (details.Length > 0 ? details : "Run tools\\skalitz_tuner.py from a terminal to see the error."),
                    Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
                return p.ExitCode;
            }
            return 0;
        }
        MessageBox.Show("Python was not found. Install Python 3 with the project requirements " +
            "(opencv-python, mediapipe, numpy, PySide6).", Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
        return 1;
    }

    static IEnumerable<string[]> PythonCandidates()
    {
        foreach (string path in Where("pyw"))
            yield return new[] { path, "-3 " };
        foreach (string path in Where("pythonw"))
        {
            if (path.IndexOf("\\WindowsApps\\pythonw", StringComparison.OrdinalIgnoreCase) >= 0)
                continue;
            yield return new[] { path, "" };
        }
    }

    static List<string> Where(string name)
    {
        var found = new List<string>();
        try
        {
            var psi = new ProcessStartInfo("where", name)
            {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                CreateNoWindow = true,
            };
            using (Process p = Process.Start(psi))
            {
                string output = p.StandardOutput.ReadToEnd();
                p.WaitForExit(3000);
                foreach (string line in output.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
                    if (File.Exists(line.Trim()))
                        found.Add(line.Trim());
            }
        }
        catch (Exception)
        {
        }
        return found;
    }
}
