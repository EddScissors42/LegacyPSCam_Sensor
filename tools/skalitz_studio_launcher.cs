// Skalitz Studio launcher: SkalitzStudio.exe in the project root (same idea as LPSSkalitz.exe).
// Opens tools\skalitz_studio.py with a windowless Python (pyw -3, then pythonw), never the Store alias.
// Rebuild with:  python tools/build_studio_launcher.py
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("Skalitz Studio")]
[assembly: AssemblyProduct("Skalitz Studio")]
[assembly: AssemblyDescription("Skalitz Studio - development viewer for the Skalitz Tracking Engine")]
[assembly: AssemblyFileVersion("1.0.0.0")]
[assembly: AssemblyVersion("1.0.0.0")]

static class SkalitzStudioLauncher
{
    const string Title = "Skalitz Studio";

    [STAThread]
    static int Main(string[] args)
    {
        string baseDir = AppDomain.CurrentDomain.BaseDirectory;
        string script = Path.Combine(baseDir, "tools", "skalitz_studio.py");
        if (!File.Exists(script))
        {
            MessageBox.Show("Could not find tools\\skalitz_studio.py next to SkalitzStudio.exe:\n" + script,
                Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }

        string extra = "";
        foreach (string a in args)
            extra += " \"" + a.Replace("\"", "\\\"") + "\"";

        string errorLog = Path.Combine(Path.GetTempPath(), "skalitz_studio_error.log");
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
                continue;   // this Python is not installed: try the next one
            }
            if (p == null)
                continue;
            if (p.WaitForExit(4000) && p.ExitCode != 0)
            {
                string details = "";
                if (File.Exists(errorLog) && File.GetLastWriteTime(errorLog) >= started.AddSeconds(-1))
                {
                    details = File.ReadAllText(errorLog);
                    if (details.Length > 1500)
                        details = "..." + details.Substring(details.Length - 1500);
                }
                MessageBox.Show("Skalitz Studio closed while starting (exit code " + p.ExitCode + ").\n\n" +
                    (details.Length > 0 ? details : "Run tools\\skalitz_studio.py from a terminal to see the error."),
                    Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
                return p.ExitCode;
            }
            return 0;
        }
        MessageBox.Show("Python was not found. Install Python 3 with the project requirements " +
            "(opencv-python, mediapipe, numpy, PySide6).", Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
        return 1;
    }

    // { executable, arguments before the script }
    static IEnumerable<string[]> PythonCandidates()
    {
        foreach (string path in Where("pyw"))
            yield return new[] { path, "-3 " };
        foreach (string path in Where("pythonw"))
        {
            // %LOCALAPPDATA%\Microsoft\WindowsApps\pythonw.exe is the Microsoft Store alias, not a Python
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
